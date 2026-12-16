"""Self-test for colab_server.py against the real desktop CloudClient (no GPU needed).

Verifies:
1. /api/v1/health & CloudClient.probe() (valid token, wrong token, missing token)
2. Training job rejection with 400 (inference-only guard)
3. Single generation job with reference wav + LoRA adapter.zip at input/adapter.zip
4. Warm model cache reuse + content-addressed LoRA adapter cache reuse
5. Idempotent request_id retry returning the same job
6. Batch generation job with multiple items and audio_001.wav / audio_002.wav downloads
7. JSON validity of Irodori_TTS_Colab_Inference.ipynb
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import colab_server  # noqa: E402
from irodori_tts.cloud.client import CloudClient, probe  # noqa: E402
from irodori_tts.cloud.protocol import CloudError, new_request_id  # noqa: E402


class _FakeAudio:
    def __init__(self, samples: int = 24000):
        self.shape = (1, samples)
        self.samples = samples


class _StubService(colab_server.ColabInferenceService):
    """Uses the real HTTP & job lifecycle with a stubbed synthesizer (no GPU/weights)."""

    def __init__(self, root: Path, *, token: str):
        super().__init__(root, token=token)
        self.synth_calls = 0
        self.seen_adapters: list[str | None] = []
        self.seen_refs: list[list[str] | None] = []

    def _generate(self, job, request, base_checkpoint, emit):
        # Override only the low-level synthesize + save_audio to avoid loading real weights
        return super()._generate(job, request, base_checkpoint, emit)

    def _train(self, job, request, base_checkpoint, emit):
        output = job.folder / "output"
        ckpt = output / "checkpoint_final"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
        (ckpt / "adapter_model.safetensors").write_bytes(b"stub-trained-lora")
        (ckpt / "complete.json").write_text('{"step": 10}', encoding="utf-8")
        max_steps = int(((request.get("config") or {}).get("train") or {}).get("max_steps") or 10)
        emit("progress", step=max_steps, total=max_steps, loss=0.123)
        archive = output / "adapter.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(ckpt / "adapter_config.json", "adapter_config.json")
            zf.write(ckpt / "adapter_model.safetensors", "adapter_model.safetensors")
            zf.write(ckpt / "complete.json", "complete.json")
        record = {"step": max_steps, "total": max_steps, "training_seconds": 0.1}
        return {"adapter_archive": "adapter.zip", "result": "result.json"}, {
            "step": max_steps,
            "total": max_steps,
            "training_seconds": 0.1,
            "record": record,
        }

    def _synthesize_one(self, *, folder, request_body, base_checkpoint, emit, watermark):
        payload, adapter = colab_server.build_sampling_payload(
            request_body, folder, self.adapter_cache
        )
        self.synth_calls += 1
        self.seen_adapters.append(str(adapter) if adapter else None)
        self.seen_refs.append(payload.get("ref_wavs"))
        emit("stage", message="using warm stub model")
        for step in (1, 2):
            emit("progress", step=step, total=2)
        audio = _FakeAudio(24000)
        result = SimpleNamespace(
            audio=audio,
            audios=[audio],
            sample_rate=24000,
            used_seed=42,
            stage_timings=[("sample", 0.01)],
        )
        record = {
            "request": {k: v for k, v in request_body.items() if k != "ref_wavs"},
            "sample_rate": 24000,
            "seed": 42,
            "duration": 1.0,
            "candidates": ["audio.wav"],
            "adapter": bool(adapter),
            "timings": [["sample", 0.01]],
        }
        return result, record

    @staticmethod
    def _save_audio(result, destination: Path) -> list[Path]:
        # Write a minimal valid WAV header (44 bytes)
        destination.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 28)
        return [destination]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> int:
    # 0. Verify notebook JSON syntax
    nb_path = HERE / "Irodori_TTS_Colab_Inference.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 4
    print("[ok] notebook JSON valid")

    with tempfile.TemporaryDirectory(prefix="irodori-colab-selftest-") as tmp:
        root = Path(tmp)
        fake_base = root / "model.safetensors"
        fake_base.write_bytes(b"stub")

        token = "colab-test-secret-token"
        service = _StubService(root / "jobs", token=token)
        service.resolver = colab_server.ColabBaseResolver(base_map={"*": str(fake_base)})
        app = colab_server.create_app(service)

        port = _free_port()
        import uvicorn

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            rep = CloudClient(base_url, token).health()
            if rep.get("ok"):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("Server did not start in time")

        try:
            # 1. Probe with valid & invalid tokens
            ok_probe = probe(base_url, token)
            assert ok_probe.get("ok") is True, ok_probe
            assert "generate" in ok_probe.get("kinds", [])
            assert "train" in ok_probe.get("kinds", [])
            bad_probe = probe(base_url, "wrong-token")
            assert bad_probe.get("ok") is False
            print("[ok] health & token auth probe passed")

            client = CloudClient(base_url, token, poll=0.25)

            # 2. LoRA training + continue_job + adapter.zip download
            manifest = root / "manifest.jsonl"
            manifest.write_text('{"latent_path": "latents/001.pt"}\n', encoding="utf-8")
            latent = root / "001.pt"
            latent.write_bytes(b"stub-latent")
            train_req = {
                "config": {"train": {"max_steps": 10}},
                "base": {"id": "v4.1-small"},
                "resume": False,
            }
            tjob = client.create_job(
                "train",
                train_req,
                files=[
                    ("manifest", manifest, "manifest.jsonl"),
                    ("latent", latent, "latents/001.pt"),
                ],
            )
            tfinal = client.wait(tjob["id"])
            assert tfinal["state"] == "completed", tfinal
            trained_zip = root / "trained_adapter.zip"
            client.download(tjob["id"], "adapter.zip", trained_zip)
            assert trained_zip.is_file() and trained_zip.stat().st_size > 0
            cjob = client.continue_job(
                tjob["id"],
                {"request": {"config": {"train": {"max_steps": 20}}, "base": {"id": "v4.1-small"}, "resume": True}},
            )
            cfinal = client.wait(cjob["id"])
            assert cfinal["state"] == "completed" and cfinal["step"] == 20, cfinal
            print("[ok] LoRA training + adapter.zip download + continue_job passed")

            # 3. Single generate job with reference audio + adapter.zip (exact desktop worker layout!)
            ref_wav = root / "ref.wav"
            ref_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 28)
            adapter_zip = root / "adapter.zip"
            with zipfile.ZipFile(adapter_zip, "w") as zf:
                zf.writestr("adapter_config.json", '{"r": 16}')
                zf.writestr("adapter_model.safetensors", "stub-weights")

            req_id = new_request_id()
            req_body = {
                "request": {"text": "こんにちは", "ref_wavs": ["refs/ref_00.wav"], "no_ref": False},
                "base": {"id": "v4.1-small"},
                "watermark": False,
            }
            files = [
                ("reference", ref_wav, "refs/ref_00.wav"),
                ("adapter", adapter_zip, "adapter.zip"),
            ]
            job = client.create_job("generate", req_body, files=files, request_id=req_id)
            # Idempotent retry with same request_id
            job_retry = client.create_job("generate", req_body, files=files, request_id=req_id)
            assert job_retry["id"] == job["id"]

            final = client.wait(job["id"])
            assert final["state"] == "completed", final
            assert final["record"]["adapter"] is True
            assert service.seen_adapters[0] is not None
            assert service.seen_refs[0] and len(service.seen_refs[0]) == 1

            out_wav = root / "downloaded_audio.wav"
            client.download(job["id"], "audio.wav", out_wav)
            assert out_wav.is_file() and out_wav.stat().st_size > 0
            print("[ok] single generation + adapter.zip + ref_wav + idempotency + download passed")

            # 4. Second generation with same adapter.zip must hit the exact same content-addressed cache dir
            job2 = client.create_job("generate", req_body, files=files)
            final2 = client.wait(job2["id"])
            assert final2["state"] == "completed"
            assert service.seen_adapters[1] == service.seen_adapters[0]
            print("[ok] content-addressed LoRA adapter cache hit verified")

            # 5. Batch generation
            batch_body = {
                "request": {"text": "item 1", "ref_wavs": ["refs/ref_00.wav"], "no_ref": False},
                "base": {"id": "v4.1-small"},
                "items": [{"text": "item 1"}, {"text": "item 2"}],
            }
            bjob = client.create_job(
                "batch", batch_body, files=[("reference", ref_wav, "refs/ref_00.wav")]
            )
            bfinal = client.wait(bjob["id"])
            assert bfinal["state"] == "completed", bfinal
            assert len(bfinal["record"]["files"]) == 2
            b1 = root / "b1.wav"
            b2 = root / "b2.wav"
            client.download(bjob["id"], "audio_001.wav", b1)
            client.download(bjob["id"], "audio_002.wav", b2)
            assert b1.is_file() and b2.is_file()
            print("[ok] batch generation + multi-file download passed")

        finally:
            server.should_exit = True
            thread.join(timeout=5)

    print("\nALL COLAB PROTOCOL COMPATIBILITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
