"""Google Colab-adapted backend (inference + LoRA training) for Irodori-TTS-Desktop.

Wire-compatible with ``irodori_tts.cloud.client.CloudClient`` (PROTOCOL_VERSION = 1),
so the existing Irodori-TTS-Desktop app connects to it via Settings -> Cloud backend
without any modification to the desktop app or upstream repository files.

Key Colab adaptations compared to ``irodori_tts.cloud.server``:
1. Warm VRAM model cache for inference: keeps ``InferenceRuntime`` loaded across
   generation requests instead of reloading weights on every single clip.
2. Automatic VRAM handoff for LoRA training: unloads the warm inference cache
   before starting ``train.py`` so the full Colab GPU memory (e.g. 15 GiB T4) is
   available for training, and supports ``--stop-file`` & ``/continue`` resume.
3. Content-addressed LoRA adapter cache + upload path fix: supports both
   ``input/adapter.zip`` (what ``worker.py`` actually uploads) and
   ``input/adapter/*.zip``, hashing the archive so repeated requests with the same
   trained voice reuse the cached PEFT adapter in VRAM.
4. Smart precision selection for Colab GPUs (T4 / L4 / A100): avoids slow bf16
   software emulation on Turing/Volta GPUs (T4, compute capability < 8.0) when
   running v4.1-small, while using native bf16 on Ampere+ (L4/A100) or when needed
   for large models.
5. Supports base model variants (standard / low_vram / fast MeanFlow) and Google
   Drive model caching via ``--base-map`` / ``--cache-dir``.

Usage:
    python colab_server.py --host 127.0.0.1 --port 7863 --token <secret>
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _ensure_repo_on_sys_path(repo_dir: str | Path | None = None) -> Path | None:
    """Locate the directory containing ``irodori_tts/`` and prepend it to ``sys.path``."""
    here = Path(__file__).resolve().parent
    candidates: list[Path] = []
    if repo_dir:
        candidates.append(Path(repo_dir).resolve())
    env_repo = os.environ.get("IRODORI_REPO")
    if env_repo:
        candidates.append(Path(env_repo).resolve())
    # Sibling layouts:
    #   <workspace>/colab_inference/colab_server.py + <workspace>/app/irodori_tts
    #   <repo>/colab_inference/colab_server.py      + <repo>/irodori_tts
    #   /content/irodori-cloudtranin-v1/irodori_tts
    candidates.extend(
        [
            here.parent / "app",
            here.parent,
            here,
            Path.cwd() / "app",
            Path.cwd(),
            Path("/content/irodori-cloudtranin-v1"),
            Path("/content/irodori-cloudtranin-v1/app"),
            Path("/content/Irodori-TTS-Desktop/app"),
        ]
    )
    for candidate in candidates:
        if (candidate / "irodori_tts" / "__init__.py").is_file():
            text = str(candidate)
            if text not in sys.path:
                sys.path.insert(0, text)
            return candidate
    return None


_bootstrap_repo = _ensure_repo_on_sys_path()

from irodori_tts.cloud.protocol import (  # noqa: E402
    FINAL_STATES,
    KINDS,
    PROTOCOL_VERSION,
    REQUEST_ID_HEADER,
    TOKEN_HEADER,
    read_json,
    valid_request_id,
    write_json,
)

try:  # pragma: no cover
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = Request = FileResponse = JSONResponse = None


SUPPORTED_KINDS = tuple(KINDS)
NAME_HEADER = "X-Irodori-Name"
MAX_EVENTS_PER_READ = 2000
KEEP_JOBS = 40
MAX_CACHED_ADAPTERS = 8
DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"


class JobError(Exception):
    """HTTP error returned to the client."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class Stopped(Exception):
    """Raised when a running job is cancelled."""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log_line(text: Any, limit: int = 400) -> str:
    return " ".join(str(text or "").split())[:limit]


def safe_name(name: str) -> str:
    import re

    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(str(name)).name).strip("._")
    return (cleaned or "file")[:120]


def upload_target(folder: Path, name: str) -> Path:
    """Resolve an uploaded file path strictly inside ``folder/input``."""
    relative = Path(str(name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise JobError(400, "an uploaded file has an unsafe name")
    base = (folder / "input").resolve()
    target = base.joinpath(*[safe_name(part) for part in relative.parts])
    if not target.resolve().is_relative_to(base):
        raise JobError(400, "an uploaded file has an unsafe name")
    return target


def gpu_report() -> tuple[str, str]:
    """Return ``(device, gpu_name)`` without forcing a heavy torch import."""
    gpu = ""
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            gpu = probe.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        gpu = ""
    return ("cuda" if gpu else "cpu"), gpu


def select_precision(mode: str, checkpoint: Path) -> str:
    """Choose ``bf16`` or ``fp32`` for Colab GPUs.

    On Tesla T4 (compute capability 7.5, no native bf16), PyTorch emulates bf16 in
    software which is noticeably slower than fp32 for v4.1-small (~6.5 GB in fp32,
    easily fitting in T4's 15 GiB VRAM). On Ampere+ (L4/A100, sm >= 8.0) bf16 is
    native and both faster and smaller. For v4-large on < 24 GiB VRAM, bf16 is
    chosen so the checkpoint fits in VRAM.
    """
    mode = (mode or "auto").strip().lower()
    if mode in ("fp32", "bf16"):
        return mode
    import torch

    if not torch.cuda.is_available():
        return "fp32"
    major, _minor = torch.cuda.get_device_capability(0)
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if major >= 8:
        return "bf16"
    # Turing/Volta (e.g., Colab Free T4): check file size (> 6 GiB -> v4-large -> needs bf16)
    try:
        ckpt_gib = checkpoint.stat().st_size / (1024**3)
    except OSError:
        ckpt_gib = 0.0
    if ckpt_gib > 6.0 and total_gib < 24.0:
        return "bf16"
    return "fp32"


def codec_repo() -> str:
    try:
        from irodori_tts.desktop.resources import CODEC_REPO

        return CODEC_REPO
    except Exception:
        return DEFAULT_CODEC_REPO


class ColabBaseResolver:
    """Resolve base checkpoints with optional variant support (standard / low_vram / fast)."""

    def __init__(
        self,
        *,
        base_map: dict[str, str] | None = None,
        cache: Path | None = None,
        resource_root: Path | None = None,
        default_variant: str = "standard",
    ):
        self.base_map = {str(k): Path(v) for k, v in (base_map or {}).items()}
        self.cache = Path(cache) if cache else Path.home() / ".cache" / "irodori-colab"
        self.resource_root = Path(resource_root) if resource_root else None
        self.default_variant = (default_variant or "standard").strip().lower()

    def resolve(self, base: dict | None, model_hint: str | None = None) -> tuple[Path, str]:
        base = base if isinstance(base, dict) else {}
        variant = self._pick_variant(model_hint)

        # 1. Explicit --base-map match (supports "v4.1-small:fast", "v4.1-small", repo, or "*")
        lookup_keys: list[str] = []
        base_id = base.get("id")
        base_repo = base.get("repo")
        if base_id and variant != "standard":
            lookup_keys.append(f"{base_id}:{variant}")
        if base_id:
            lookup_keys.append(str(base_id))
        if base_repo:
            lookup_keys.append(str(base_repo))
        lookup_keys.append("*")

        for key in lookup_keys:
            if key in self.base_map:
                path = self._checkpoint_in(self.base_map[key])
                if path is not None:
                    return path, str(base.get("name") or key)
                raise RuntimeError(
                    f"the --base-map entry for {key} has no model file: {self.base_map[key]}"
                )

        # 2. Fall back to desktop catalog & Hugging Face download (with variant support)
        from irodori_tts.desktop import base_models

        entry = None
        if base_id:
            entry = base_models.catalog_base(str(base_id))
        if entry is None and isinstance(base.get("architecture"), dict):
            arch = base["architecture"]
            entry = next((c for c in base_models.CATALOG if c.architecture == arch), None)
        if entry is None:
            entry = base_models.default_catalog_base()

        # Check local desktop resources if provided
        if self.resource_root is not None:
            try:
                reg = base_models.load_registry(self.resource_root)
                match = base_models.match_record(base, reg)
                if match.base is not None:
                    if variant != "standard" and variant in match.base.variants:
                        return Path(match.base.variants[variant]), f"{match.base.name} ({variant})"
                    if match.base.checkpoint is not None:
                        return Path(match.base.checkpoint), match.base.name
            except Exception:
                pass

        # Download from Hugging Face into persistent cache
        if variant != "standard":
            var_spec = entry.variant(variant)
            if var_spec is not None:
                ckpt = self._download_from_hub(
                    repo_id=var_spec.repo,
                    local_dir=self.cache / "bases" / f"{entry.id}-{variant}",
                    allow_patterns=[var_spec.model_file, "tokenizer/*", "NOTICE", "*.json"],
                    preferred_file=var_spec.model_file,
                )
                return ckpt, f"{entry.name} ({variant})"

        ckpt = self._download_from_hub(
            repo_id=entry.repo,
            local_dir=self.cache / "bases" / entry.id,
            allow_patterns=["model.safetensors", "tokenizer/*", "NOTICE", "*.json"],
            preferred_file="model.safetensors",
        )
        return ckpt, entry.name

    def _pick_variant(self, model_hint: str | None) -> str:
        hint = (model_hint or "").strip().lower()
        if hint in ("low_vram", "fast"):
            return hint
        if self.default_variant in ("low_vram", "fast"):
            return self.default_variant
        return "standard"

    @staticmethod
    def _checkpoint_in(path: Path) -> Path | None:
        if path.is_file():
            return path
        for rel in (
            "model.safetensors",
            "int8-weight-only/model.safetensors",
            "model.safetensors.index.json",
        ):
            candidate = path / rel
            if candidate.is_file():
                return candidate
        found = sorted(path.glob("*.safetensors"))
        return found[0] if found else None

    def _download_from_hub(
        self,
        *,
        repo_id: str,
        local_dir: Path,
        allow_patterns: list[str],
        preferred_file: str,
    ) -> Path:
        preferred = local_dir / preferred_file
        tokenizer = local_dir / "tokenizer" / "tokenizer.json"
        if preferred.is_file() and tokenizer.is_file():
            return preferred
        from huggingface_hub import snapshot_download

        local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
        )
        if preferred.is_file():
            return preferred
        found = self._checkpoint_in(local_dir)
        if found is None:
            raise RuntimeError(f"the download of {repo_id} produced no checkpoint")
        return found


class RuntimeCache:
    """Keeps one ``InferenceRuntime`` warm in GPU VRAM between jobs."""

    def __init__(self, *, precision_mode: str = "auto", codec_device: str = "auto"):
        self.precision_mode = precision_mode
        self.codec_device = codec_device
        self._lock = threading.Lock()
        self._key: Any = None
        self._runtime: Any = None

    def get(self, checkpoint: Path, emit) -> Any:
        import torch
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        device = "cuda" if torch.cuda.is_available() else "cpu"
        precision = select_precision(self.precision_mode, checkpoint)
        c_device = device if self.codec_device == "auto" else self.codec_device
        key = RuntimeKey(
            checkpoint=str(checkpoint),
            model_device=device,
            model_precision=precision,
            codec_repo=codec_repo(),
            codec_device=c_device,
            codec_precision="fp32",
        )
        with self._lock:
            if self._runtime is not None and self._key == key:
                # Evict if too many distinct LoRA adapters accumulated on the PEFT model
                loaded_adapters = getattr(self._runtime, "_lora_adapter_names", {})
                if len(loaded_adapters) < MAX_CACHED_ADAPTERS:
                    emit("stage", message=f"using warm model ({precision} on {device})")
                    return self._runtime
                emit("stage", message="refreshing warm model cache (adapter limit reached)")
                self._unload_unlocked()

            if self._runtime is not None:
                emit("stage", message="switching cached voice model")
                self._unload_unlocked()

            emit("stage", message=f"loading voice model ({precision} on {device})")
            self._runtime = InferenceRuntime.from_key(key)
            self._key = key
            return self._runtime

    def unload(self) -> bool:
        with self._lock:
            return self._unload_unlocked()

    def _unload_unlocked(self) -> bool:
        if self._runtime is None:
            return False
        try:
            self._runtime.unload()
        except Exception:
            pass
        self._runtime = None
        self._key = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return True

    def status(self) -> dict:
        with self._lock:
            if self._runtime is None or self._key is None:
                return {"loaded": False}
            return {
                "loaded": True,
                "checkpoint": Path(self._key.checkpoint).name,
                "device": self._key.model_device,
                "precision": self._key.model_precision,
                "cached_adapters": len(getattr(self._runtime, "_lora_adapter_names", {})),
            }


def _find_uploaded_adapter_zip(folder: Path) -> Path | None:
    """Locate an uploaded LoRA adapter zip.

    ``irodori_tts.cloud.worker`` uploads the archive as ``adapter.zip`` (landing at
    ``folder/input/adapter.zip``), while ``runners.py`` looked under
    ``folder/input/adapter/*.zip``. Support both!
    """
    direct = folder / "input" / "adapter.zip"
    if direct.is_file():
        return direct
    nested = folder / "input" / "adapter"
    if nested.is_dir():
        zips = sorted(nested.glob("*.zip"))
        if zips:
            return zips[0]
    return None


def unpack_adapter_cached(folder: Path, cache_root: Path) -> Path | None:
    """Unpack uploaded LoRA zip into a content-addressed cache directory."""
    archive_path = _find_uploaded_adapter_zip(folder)
    if archive_path is None:
        return None
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()[:16]
    target = cache_root / digest
    ready_marker = target / ".unpacked"
    if ready_marker.is_file():
        return target
    stage = cache_root / f".{digest}.{os.getpid()}.partial"
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or member.is_dir():
                continue
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    (stage / ".unpacked").write_text(digest, encoding="utf-8")
    if target.exists():
        shutil.rmtree(stage, ignore_errors=True)
        return target
    stage.replace(target)
    return target


def reference_paths(folder: Path, request: dict) -> list[str]:
    found: list[str] = []
    for name in request.get("ref_wavs") or []:
        candidate = folder / "input" / "refs" / Path(str(name)).name
        if candidate.is_file():
            found.append(str(candidate))
    return found


def build_sampling_payload(
    request: dict, folder: Path, adapter_cache: Path
) -> tuple[dict, Path | None]:
    payload = dict(request)
    refs = reference_paths(folder, request)
    payload["ref_wavs"] = refs or None
    payload["no_ref"] = not refs
    payload.pop("lora_adapter", None)
    adapter = unpack_adapter_cached(folder, adapter_cache)
    if adapter is not None:
        payload["lora_adapter"] = str(adapter)
    for key in (
        "num_candidates",
        "num_steps",
        "seed",
        "seconds",
        "duration_scale",
        "cfg_scale_text",
        "cfg_scale_caption",
        "cfg_scale_speaker",
        "speaker_kv_scale",
        "trim_tail",
        "max_ref_seconds",
        "caption",
    ):
        if payload.get(key) is None:
            payload.pop(key, None)
    return payload, adapter


@dataclass
class Job:
    id: str
    kind: str
    request_id: str = ""
    state: str = "queued"
    created: str = field(default_factory=now)
    started: str | None = None
    ended: str | None = None
    step: int = 0
    total: int = 0
    message: str = ""
    error: str | None = None
    artifacts: dict = field(default_factory=dict)
    device: str = ""
    gpu: str = ""
    elapsed_seconds: float | None = None
    training_seconds: float | None = None
    record: dict | None = None
    cancel_requested: bool = False
    sequence: int = 0
    thread: threading.Thread | None = None
    root: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def folder(self) -> Path:
        return (self.root or Path(".")) / "jobs" / self.id

    @property
    def stop_file(self) -> Path:
        return self.folder / "stop"

    @property
    def event_log(self) -> Path:
        return self.folder / "events.jsonl"

    def public(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "created": self.created,
            "started": self.started,
            "ended": self.ended,
            "step": self.step,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "artifacts": dict(self.artifacts),
            "device": self.device,
            "gpu": self.gpu,
            "elapsed_seconds": self.elapsed_seconds,
            "training_seconds": self.training_seconds,
            "record": self.record,
            "cancel_requested": self.cancel_requested,
            "protocol": PROTOCOL_VERSION,
            "request_id": self.request_id,
        }


PERSISTED = tuple(
    name for name in Job.__dataclass_fields__ if name not in {"thread", "root", "lock"}
)


class Registry:
    def __init__(self, root: Path, *, token: str = "", keep: int = KEEP_JOBS):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs_root = self.root / "jobs"
        self.jobs_root.mkdir(exist_ok=True)
        self.token = token.strip()
        self.keep = max(1, int(keep))
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.requests: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted(self.jobs_root.glob("*/job.json")):
            data = read_json(path, {})
            if not isinstance(data, dict) or not data.get("id"):
                continue
            job = Job(**{k: data[k] for k in PERSISTED if k in data}, root=self.root)
            if job.state not in FINAL_STATES:
                job.state = "failed"
                job.error = "the Colab inference server restarted while this job was running"
                job.ended = now()
                self._persist(job)
            self.jobs[job.id] = job
            if job.request_id:
                self.requests[job.request_id] = job.id
        self._prune()

    def _persist(self, job: Job) -> None:
        write_json(job.folder / "job.json", {k: getattr(job, k) for k in PERSISTED})

    def _prune(self) -> None:
        if len(self.jobs) <= self.keep:
            return
        finished = sorted(
            (j for j in self.jobs.values() if j.state in FINAL_STATES),
            key=lambda j: j.ended or j.created,
        )
        for job in finished[: len(self.jobs) - self.keep]:
            self.remove(job.id)

    def remove(self, job_id: str) -> None:
        job = self.jobs.pop(job_id, None)
        if job is not None:
            self.requests.pop(job.request_id, None)
        shutil.rmtree(self.jobs_root / job_id, ignore_errors=True)

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobError(404, "no such job")
        return job

    def create(self, kind: str, request_id: str) -> tuple[Job, bool]:
        import uuid

        with self.lock:
            known = self.requests.get(request_id)
            if known and known in self.jobs:
                return self.jobs[known], False
            job = Job(
                id=uuid.uuid4().hex,
                kind=kind,
                request_id=request_id,
                state="queued",
                root=self.root,
            )
            job.folder.mkdir(parents=True)
            self.jobs[job.id] = job
            self.requests[request_id] = job.id
            self._persist(job)
            self._prune()
        return job, True

    def recent(self, limit: int = 50) -> list[dict]:
        jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.public() for j in jobs[: max(1, min(limit, 200))]]

    def running(self) -> int:
        return sum(1 for j in self.jobs.values() if j.state not in FINAL_STATES)

    def emit(self, job: Job, kind: str, **values) -> None:
        with job.lock:
            job.sequence += 1
            event = {
                "task_id": job.id,
                "sequence": job.sequence,
                "type": kind,
                "time": now(),
                **values,
            }
            with job.event_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                stream.flush()
        for key in ("step", "total", "message"):
            if values.get(key) is not None:
                setattr(job, key, values[key])

    def events(self, job: Job, since: int = 0, limit: int = 500) -> list[dict]:
        path = job.event_log
        if not path.is_file():
            return []
        out = []
        cap = min(max(1, limit), MAX_EVENTS_PER_READ)
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and int(event.get("sequence") or 0) > since:
                    out.append(event)
                    if len(out) >= cap:
                        break
        return out

    def cancel(self, job: Job) -> dict:
        if job.state in FINAL_STATES:
            return job.public()
        job.cancel_requested = True
        job.message = "stopping at the next safe boundary"
        job.stop_file.touch()
        self.emit(job, "stage", message=job.message)
        self._persist(job)
        return job.public()

    def finish(self, job: Job, state: str, *, error: str | None = None, **values) -> None:
        job.state = state
        job.ended = now()
        job.error = error
        for key, value in values.items():
            if hasattr(job, key):
                setattr(job, key, value)
        if job.started and job.ended:
            try:
                job.elapsed_seconds = round(
                    time.mktime(time.strptime(job.ended, "%Y-%m-%dT%H:%M:%S%z"))
                    - time.mktime(time.strptime(job.started, "%Y-%m-%dT%H:%M:%S%z")),
                    1,
                )
            except (ValueError, OverflowError):
                pass
        self._persist(job)
        with self.lock:
            self._prune()

    def sweep_stalled(self) -> None:
        for job in list(self.jobs.values()):
            if job.state in FINAL_STATES:
                continue
            if job.thread is not None and not job.thread.is_alive():
                self.finish(job, "failed", error=job.error or "the job ended without a result")


def validate_job_request(kind: str, request: dict, folder: Path) -> None:
    if not isinstance(request, dict):
        raise JobError(400, "the request must be a JSON object")
    if kind not in SUPPORTED_KINDS:
        raise JobError(400, f"unknown job kind: {kind}")
    if kind == "train":
        config = request.get("config")
        if not isinstance(config, dict) or not isinstance(config.get("train"), dict):
            raise JobError(400, "a training job needs the run configuration")
        if not (folder / "input" / "manifest.jsonl").is_file():
            raise JobError(400, "a training job needs the dataset manifest")
        if not isinstance(request.get("base"), dict):
            raise JobError(400, "a training job needs the base model record")
        return
    body = request.get("request")
    if not isinstance(body, dict) or not str(body.get("text") or "").strip():
        raise JobError(400, "a generation job needs the text to speak")
    if kind == "batch" and not request.get("items"):
        raise JobError(400, "a batch job needs items")


class ColabInferenceService:
    """Colab cloud service supporting both LoRA training and warm-cached inference."""

    def __init__(
        self,
        root: Path,
        *,
        token: str = "",
        base_map: dict[str, str] | None = None,
        cache_dir: Path | None = None,
        resource_root: Path | None = None,
        default_variant: str = "standard",
        precision: str = "auto",
        codec_device: str = "auto",
        keep: int = KEEP_JOBS,
        concurrency: int = 1,
    ):
        self.root = Path(root).resolve()
        self.registry = Registry(self.root, token=token, keep=keep)
        self.adapter_cache = self.root / "adapters_cache"
        self.adapter_cache.mkdir(parents=True, exist_ok=True)
        self.resolver = ColabBaseResolver(
            base_map=base_map,
            cache=cache_dir,
            resource_root=resource_root,
            default_variant=default_variant,
        )
        self.runtime_cache = RuntimeCache(precision_mode=precision, codec_device=codec_device)
        self.device, self.gpu = gpu_report()
        self.concurrency = max(1, int(concurrency))
        self.slots = threading.Semaphore(self.concurrency)

    @property
    def token(self) -> str:
        return self.registry.token

    def health(self) -> dict:
        return {
            "ok": True,
            "app": "Irodori TTS Colab backend",
            "protocol": PROTOCOL_VERSION,
            "kinds": list(SUPPORTED_KINDS),
            "device": self.device,
            "gpu": self.gpu,
            "token_required": bool(self.token),
            "running": self.registry.running(),
            "torch": self._torch_version(),
            "warm_model": self.runtime_cache.status(),
        }

    @staticmethod
    def _torch_version() -> str | None:
        try:
            import importlib.metadata

            return importlib.metadata.version("torch")
        except Exception:
            return None

    def start_job(self, kind: str, request: dict, request_id: str, uploads) -> dict:
        if kind not in SUPPORTED_KINDS:
            raise JobError(400, f"unknown job kind: {kind}")
        if not valid_request_id(request_id):
            raise JobError(400, "the request id is missing or malformed")
        known = self.registry.requests.get(request_id)
        if known:
            return self.registry.get(known).public()
        job, created = self.registry.create(kind, request_id)
        if not created:
            return job.public()
        try:
            for name, source in uploads:
                target = upload_target(job.folder, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as sink:
                    shutil.copyfileobj(source, sink, 1024 * 1024)
            write_json(job.folder / "request.json", {"kind": kind, "request": request})
            validate_job_request(kind, request, job.folder)
        except BaseException as exc:  # noqa: BLE001
            self.registry.finish(job, "failed", error=log_line(exc))
            self.registry.remove(job.id)
            if isinstance(exc, JobError):
                raise
            raise JobError(400, f"the job could not be prepared: {log_line(exc)}") from exc
        thread = threading.Thread(
            target=self._run_gated, args=(job,), name=f"colab-job-{job.id[:8]}", daemon=True
        )
        job.thread = thread
        thread.start()
        return job.public()

    def _run_gated(self, job: Job) -> None:
        while not self.slots.acquire(timeout=1.0):
            if job.cancel_requested:
                self.registry.finish(job, "cancelled", message="cancelled while queued")
                return
        try:
            self._run(job)
        finally:
            self.slots.release()

    def cancel(self, job_id: str) -> dict:
        return self.registry.cancel(self.registry.get(job_id))

    def continue_job(self, job_id: str, body: dict) -> dict:
        """Continue a finished LoRA training job on to a larger step budget."""
        job = self.registry.get(job_id)
        if job.kind != "train":
            raise JobError(400, "only a training job can be continued")
        if job.state == "running":
            raise JobError(409, "the job is still running")
        if job.state not in FINAL_STATES:
            raise JobError(409, "the job has not finished yet")
        request = body.get("request") if isinstance(body.get("request"), dict) else {}
        if not isinstance(request.get("config"), dict):
            raise JobError(400, "continuing a job needs the run configuration")
        if job.thread is not None and job.thread.is_alive():
            raise JobError(409, "the job is still running")
        write_json(job.folder / "request.json", {"kind": "train", "request": request})
        job.state = "queued"
        job.ended = None
        job.error = None
        job.cancel_requested = False
        job.message = "queued to continue"
        job.stop_file.unlink(missing_ok=True)
        self.registry._persist(job)
        self.registry.emit(job, "stage", message="continuing from the last checkpoint")
        thread = threading.Thread(
            target=self._run_gated, args=(job,), name=f"colab-job-{job.id[:8]}", daemon=True
        )
        job.thread = thread
        thread.start()
        return job.public()

    def job(self, job_id: str) -> dict:
        self.registry.sweep_stalled()
        return self.registry.get(job_id).public()

    def events(self, job_id: str, since: int = 0, limit: int = 500) -> list[dict]:
        return self.registry.events(self.registry.get(job_id), since=since, limit=limit)

    def jobs(self, limit: int = 50) -> list[dict]:
        self.registry.sweep_stalled()
        return self.registry.recent(limit)

    def artifact(self, job_id: str, name: str) -> Path:
        job = self.registry.get(job_id)
        if job.state != "completed":
            raise JobError(409, "the job has not completed")
        known = {Path(str(v)).name for v in job.artifacts.values()}
        safe = safe_name(name)
        if safe not in known:
            raise JobError(404, "the job has no such artifact")
        output = (job.folder / "output").resolve()
        path = (output / safe).resolve()
        if not path.is_file() or not path.is_relative_to(output):
            raise JobError(404, "the artifact is missing")
        return path

    def unload_model(self) -> dict:
        if self.registry.running() > 0:
            raise JobError(409, "cannot unload while an inference job is running")
        unloaded = self.runtime_cache.unload()
        return {"ok": True, "unloaded": unloaded}

    def _run(self, job: Job) -> None:
        job.started = now()
        job.state = "running"
        job.device = self.device
        job.gpu = self.gpu
        job.message = "preparing on Colab GPU"
        self.registry._persist(job)
        self.registry.emit(job, "running", step=0, total=job.total, message=job.message)

        def emit(kind: str, **values) -> None:
            self.registry.emit(job, kind, **values)
            if job.cancel_requested:
                raise Stopped()

        try:
            payload = read_json(job.folder / "request.json", {}) or {}
            request = payload.get("request") or {}
            output = job.folder / "output"
            output.mkdir(parents=True, exist_ok=True)
            if job.kind == "train" and request.get("resume"):
                established = read_json(job.folder / "config.json", {}) or {}
                if established.get("train"):
                    request = {
                        **request,
                        "config": {
                            **established,
                            "train": {
                                **established["train"],
                                **((request.get("config") or {}).get("train") or {}),
                            },
                        },
                    }
            if job.kind == "train":
                # Free any warm inference model from VRAM before launching train.py
                if self.runtime_cache.unload():
                    emit("stage", message="unloaded warm inference model to free VRAM for training")
                base_checkpoint, _name = self.resolver.resolve(request.get("base"))
                artifacts, result = self._train(job, request, base_checkpoint, emit)
            else:
                base_checkpoint, _name = self.resolver.resolve(
                    request.get("base"), model_hint=request.get("model")
                )
                artifacts, result = self._generate(job, request, base_checkpoint, emit)
            self.registry.finish(
                job,
                "completed",
                step=int(result.get("step") or job.step),
                total=int(result.get("total") or job.total),
                artifacts=artifacts,
                record=result.get("record"),
                training_seconds=result.get("training_seconds"),
                message="finished",
            )
        except Stopped:
            self.registry.finish(job, "cancelled", message="stopped at a safe boundary")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            # Free VRAM on OOM so the next request can recover cleanly
            if "out of memory" in str(exc).lower():
                self.runtime_cache.unload()
            self.registry.finish(job, "failed", error=log_line(exc) or "the job failed")

    def _train(self, job: Job, request: dict, base_checkpoint: Path, emit):
        from irodori_tts.cloud import runners

        config = runners.train_config(request.get("config") or {}, base_checkpoint)
        write_json(job.folder / "config.json", config)
        manifest = job.folder / "input" / "manifest.jsonl"
        resume = None
        if request.get("resume"):
            checkpoint, _step = runners.latest_checkpoint(job.folder / "output")
            if checkpoint is not None:
                resume = checkpoint
        result = runners.run_training(
            folder=job.folder,
            config=config,
            base_checkpoint=base_checkpoint,
            manifest=manifest,
            emit=emit,
            stop_file=job.stop_file,
            resume_checkpoint=resume,
        )
        artifacts = self._publish_adapter(job, runners, result)
        return artifacts, result

    def _publish_adapter(self, job: Job, runners, result: dict) -> dict:
        output = job.folder / "output"
        checkpoint = result.get("checkpoint")
        if checkpoint is None:
            raise runners.RunError("training produced no checkpoint")
        archive = output / "adapter.zip"
        runners.zip_checkpoint(checkpoint, archive)
        record = {
            "step": result.get("step"),
            "total": result.get("total"),
            "training_seconds": result.get("training_seconds"),
            "device": job.device,
            "gpu": job.gpu,
        }
        result["record"] = record
        write_json(output / "result.json", record)
        return {"adapter_archive": "adapter.zip", "result": "result.json"}

    def _synthesize_one(
        self,
        *,
        folder: Path,
        request_body: dict,
        base_checkpoint: Path,
        emit,
        watermark: bool,
    ) -> tuple[Any, dict]:
        from irodori_tts.inference_runtime import SamplingRequest

        payload, adapter = build_sampling_payload(request_body, folder, self.adapter_cache)
        sampling = SamplingRequest(**payload)
        runtime = self.runtime_cache.get(base_checkpoint, emit)
        if watermark and not getattr(runtime, "watermarker", None):
            emit("stage", message="the watermark package is absent; this clip carries no mark")

        def report_step(current, total):
            emit("progress", step=current, total=total)

        emit("stage", message=f"sampling {sampling.num_steps or 40} steps")
        result = runtime.synthesize(sampling, step_callback=report_step)
        record = {
            "request": {k: v for k, v in request_body.items() if k != "ref_wavs"},
            "sample_rate": result.sample_rate,
            "seed": result.used_seed,
            "duration": round(result.audio.shape[-1] / result.sample_rate, 3),
            "candidates": [
                "audio.wav" if idx == 0 else f"audio_{idx + 1}.wav"
                for idx in range(len(getattr(result, "audios", []) or []) or 1)
            ],
            "adapter": bool(adapter),
            "timings": [[name, round(float(val), 3)] for name, val in result.stage_timings],
        }
        return result, record

    @staticmethod
    def _save_audio(result: Any, destination: Path) -> list[Path]:
        from irodori_tts.inference_runtime import save_wav

        audios = list(getattr(result, "audios", []) or [])
        if not audios:
            audios = [result.audio]
        written: list[Path] = []
        for idx, audio in enumerate(audios):
            target = (
                destination
                if idx == 0
                else destination.with_name(f"{destination.stem}_{idx + 1}{destination.suffix}")
            )
            save_wav(target, audio, result.sample_rate)
            written.append(target)
        return written

    def _generate(self, job: Job, request: dict, base_checkpoint: Path, emit):
        output = job.folder / "output"
        body = request.get("request") if isinstance(request.get("request"), dict) else {}
        watermark = bool(request.get("watermark"))

        if job.kind == "batch":
            items = request.get("items") or []
            files: list[list[str]] = []
            artifacts: dict[str, str] = {"result": "result.json"}
            for index, item in enumerate(items, 1):
                emit("stage", message=f"item {index} of {len(items)}")
                piece = {**body, "text": item.get("text") or "", "num_candidates": 1}
                if item.get("caption"):
                    piece["caption"] = item["caption"]
                result, _piece_record = self._synthesize_one(
                    folder=job.folder,
                    request_body=piece,
                    base_checkpoint=base_checkpoint,
                    emit=emit,
                    watermark=watermark,
                )
                written = self._save_audio(result, output / f"audio_{index:03d}.wav")
                names = [p.name for p in written]
                files.append(names)
                for name in names:
                    artifacts[name] = name
            if files and files[0]:
                artifacts["audio"] = files[0][0]
            record = {
                "batch": True,
                "files": files,
                "request": {k: v for k, v in body.items() if k != "ref_wavs"},
                "adapter": bool(_find_uploaded_adapter_zip(job.folder)),
            }
            write_json(output / "result.json", record)
            return artifacts, {"record": record}

        result, record = self._synthesize_one(
            folder=job.folder,
            request_body=body,
            base_checkpoint=base_checkpoint,
            emit=emit,
            watermark=watermark,
        )
        written = self._save_audio(result, output / "audio.wav")
        record["files"] = [p.name for p in written]
        write_json(output / "result.json", record)
        artifacts = {"audio": "audio.wav", "result": "result.json"}
        for p in written:
            artifacts[p.name] = p.name
        return artifacts, {"record": record}


def create_app(service: ColabInferenceService):
    if FastAPI is None:
        raise SystemExit(
            "the Colab inference server needs fastapi, python-multipart and uvicorn: "
            "pip install fastapi python-multipart uvicorn"
        )

    app = FastAPI(title="Irodori TTS Colab inference backend", version=str(PROTOCOL_VERSION))

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    def authorised(request: Request) -> bool:
        if not service.token:
            return True
        given = request.headers.get(TOKEN_HEADER) or ""
        return hmac.compare_digest(given, service.token)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.rstrip("/").endswith("/health"):
            return await call_next(request)
        if not authorised(request):
            return error(401, "missing or wrong token")
        return await call_next(request)

    @app.get("/api/v1/health")
    def health():
        return service.health()

    @app.get("/api/v1/jobs")
    def jobs(limit: int = 50):
        return {"jobs": service.jobs(limit=limit)}

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str):
        try:
            return service.job(job_id)
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.get("/api/v1/jobs/{job_id}/events")
    def events(job_id: str, since: int = 0, limit: int = 500):
        try:
            return {"events": service.events(job_id, since=since, limit=limit)}
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        try:
            return service.cancel(job_id)
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.post("/api/v1/jobs/{job_id}/continue")
    async def continue_job(job_id: str, request: Request):
        try:
            body = json.loads(await request.body() or b"{}")
        except ValueError:
            return error(400, "the body is not valid JSON")
        try:
            return service.continue_job(job_id, body if isinstance(body, dict) else {})
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.post("/api/v1/unload")
    def unload():
        try:
            return service.unload_model()
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.get("/api/v1/jobs/{job_id}/files/{name}")
    def artifact(job_id: str, name: str):
        try:
            path = service.artifact(job_id, name)
        except JobError as exc:
            return error(exc.status, exc.message)
        return FileResponse(path, filename=path.name)

    async def part_text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return (await value.read()).decode("utf-8", errors="replace")

    @app.post("/api/v1/jobs")
    async def create(request: Request):
        form = await request.form()
        kind = (await part_text(form.get("kind"))).strip()
        raw = await part_text(form.get("request"))
        if not raw:
            return error(400, "the request part is missing")
        try:
            payload = json.loads(raw)
        except ValueError:
            return error(400, "the request part is not valid JSON")
        uploads = []
        for entry in form.getlist("files"):
            if isinstance(entry, str):
                continue
            name = entry.headers.get(NAME_HEADER) if entry.headers else None
            uploads.append((name or entry.filename or "file", entry.file))
        request_id = request.headers.get(REQUEST_ID_HEADER) or ""
        try:
            return service.start_job(kind, payload, request_id, uploads)
        except JobError as exc:
            return error(exc.status, exc.message)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Irodori TTS Google Colab inference backend")
    parser.add_argument("--repo-dir", default="", help="Path to repo containing irodori_tts/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--root", default="colab-jobs", help="Job working directory")
    parser.add_argument("--cache-dir", default="", help="Model download cache directory")
    parser.add_argument("--token", default="", help="Shared secret for X-Irodori-Token")
    parser.add_argument(
        "--base-map",
        default="",
        help="Comma-separated base_id=path mappings (e.g. v4.1-small=/content/drive/...)",
    )
    parser.add_argument("--resources", default="", help="Optional desktop resources directory")
    parser.add_argument(
        "--variant",
        default="standard",
        choices=("standard", "low_vram", "fast"),
        help="Default model variant when the desktop does not request a specific one",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=("auto", "bf16", "fp32"),
        help="Model precision (auto picks fp32 on T4 for v4.1-small and bf16 on L4/A100)",
    )
    parser.add_argument(
        "--codec-device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Device for DACVAE codec (auto uses GPU when available)",
    )
    parser.add_argument("--keep", type=int, default=KEEP_JOBS, help="Finished job folders to keep")
    args = parser.parse_args(argv)

    if args.repo_dir:
        _ensure_repo_on_sys_path(args.repo_dir)

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        print(
            "refusing to listen on a public address without --token: "
            "an open port would be an open GPU",
            flush=True,
        )
        return 2

    base_map: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in args.base_map.split(","))):
        key, _, value = entry.partition("=")
        if key.strip() and value.strip():
            base_map[key.strip()] = value.strip()

    service = ColabInferenceService(
        Path(args.root),
        token=args.token,
        base_map=base_map,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        resource_root=Path(args.resources) if args.resources else None,
        default_variant=args.variant,
        precision=args.precision,
        codec_device=args.codec_device,
        keep=args.keep,
    )
    app = create_app(service)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
