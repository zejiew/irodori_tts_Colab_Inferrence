#!/usr/bin/env python3
"""Google Colab launcher for the Irodori-TTS inference backend.

Starts ``colab_server.py`` locally on 127.0.0.1:<port>, optionally pre-downloads
and warms up the base model + DACVAE codec, and exposes a public HTTPS endpoint
via Cloudflare Quick Tunnel (default, zero-signup) or ngrok so Irodori-TTS-Desktop
can connect directly from Windows/macOS/Linux.

Usage (inside a Colab cell or terminal):
    python colab_launcher.py --repo-dir /content/irodori-cloudtranin-v1
    python colab_launcher.py --drive-dir /content/drive/MyDrive/irodori-colab --variant fast
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def ensure_token(workspace: Path, explicit: str = "") -> str:
    if explicit.strip():
        return explicit.strip()
    env_token = os.environ.get("IRODORI_TOKEN", "").strip()
    if env_token:
        return env_token
    token_file = workspace / ".irodori-cloud-token"
    if token_file.is_file():
        saved = token_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    token = secrets.token_urlsafe(24)
    workspace.mkdir(parents=True, exist_ok=True)
    token_file.write_text(token, encoding="utf-8")
    try:
        token_file.chmod(0o600)
    except OSError:
        pass
    return token


def wait_for_health(port: int, timeout: float = 60.0) -> dict | None:
    url = f"http://127.0.0.1:{port}/api/v1/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    import json

                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    return None


def ensure_cloudflared(bin_dir: Path) -> Path:
    found = shutil.which("cloudflared")
    if found:
        return Path(found)
    target = bin_dir / "cloudflared"
    if target.is_file():
        return target
    bin_dir.mkdir(parents=True, exist_ok=True)
    print(f"[tunnel] Downloading cloudflared -> {target} ...", flush=True)
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(CLOUDFLARED_URL, tmp)
    tmp.replace(target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def start_cloudflare_tunnel(port: int, bin_dir: Path, timeout: float = 45.0):
    binary = ensure_cloudflared(bin_dir)
    proc = subprocess.Popen(
        [
            str(binary),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    url_holder: list[str] = []
    recent_logs: list[str] = []
    found_event = threading.Event()

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            stripped = line.strip()
            if stripped:
                recent_logs.append(stripped)
                if len(recent_logs) > 30:
                    recent_logs.pop(0)
            match = TRYCLOUDFLARE_RE.search(line)
            if match and not url_holder:
                url_holder.append(match.group(0))
                found_event.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    if not found_event.wait(timeout=timeout):
        proc.terminate()
        tail = "\n".join(recent_logs[-8:])
        raise RuntimeError(
            f"Timed out waiting for Cloudflare Tunnel URL after {timeout:.0f}s.\n{tail}"
        )
    return url_holder[0], proc


def start_ngrok_tunnel(port: int, ngrok_token: str = ""):
    try:
        from pyngrok import conf, ngrok
    except ImportError as exc:
        raise RuntimeError(
            "pyngrok is not installed. Run: pip install pyngrok"
        ) from exc

    token = ngrok_token.strip() or os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if token:
        conf.get_default().auth_token = token
    tunnel = ngrok.connect(addr=port, proto="http", bind_tls=True)
    return str(tunnel.public_url), tunnel


def prefetch_models(
    *,
    repo_dir: str,
    base_id: str,
    variant: str,
    cache_dir: Path,
    base_map: dict[str, str],
) -> None:
    """Download the requested base model and DACVAE codec ahead of time."""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import colab_server

    if repo_dir:
        colab_server._ensure_repo_on_sys_path(repo_dir)

    resolver = colab_server.ColabBaseResolver(
        base_map=base_map,
        cache=cache_dir,
        default_variant=variant,
    )
    print(f"[prefetch] Resolving base model ({base_id}, variant={variant}) ...", flush=True)
    ckpt, name = resolver.resolve({"id": base_id}, model_hint=variant)
    print(f"[prefetch] Base ready: {name} -> {ckpt}", flush=True)

    try:
        from huggingface_hub import hf_hub_download

        codec = colab_server.codec_repo()
        print(f"[prefetch] Resolving DACVAE codec ({codec}) ...", flush=True)
        weights = hf_hub_download(repo_id=codec, filename="weights.pth")
        print(f"[prefetch] Codec ready: {weights}", flush=True)
    except Exception as exc:
        print(f"[prefetch] Warning: codec prefetch skipped ({exc})", flush=True)


def print_banner(url: str, token: str, health: dict, port: int, variant: str, precision: str):
    gpu = health.get("gpu") or health.get("device") or "unknown"
    torch_ver = health.get("torch") or "unknown"
    line = "=" * 68
    print(f"\n{line}", flush=True)
    print("  Irodori-TTS Google Colab Inference Backend READY", flush=True)
    print(line, flush=True)
    print(f"  GPU / Device : {gpu} (PyTorch {torch_ver})", flush=True)
    print(f"  Variant      : {variant} | Precision: {precision}", flush=True)
    print(f"  Local Port   : http://127.0.0.1:{port}", flush=True)
    print(f"  Public URL   : {url}", flush=True)
    print(f"  Access Token : {token}", flush=True)
    print(line, flush=True)
    print("  在 Irodori-TTS-Desktop 中配置：", flush=True)
    print("    1. 打开「设置 → 云端后端」并开启开关", flush=True)
    print(f"    2. 服务器地址填写：{url}", flush=True)
    print(f"    3. 访问令牌填写：  {token}", flush=True)
    print("    4. 点击「测试连接」，显示已连接后即可直接生成语音", flush=True)
    print(f"{line}\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Irodori-TTS inference backend on Colab")
    parser.add_argument("--repo-dir", default="", help="Path to repo containing irodori_tts/")
    parser.add_argument(
        "--workspace",
        default="",
        help="Persistent directory for jobs, token, and cache (e.g. Google Drive folder)",
    )
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--token", default="", help="Access token (auto-generated if omitted)")
    parser.add_argument(
        "--tunnel",
        default="cloudflare",
        choices=("cloudflare", "ngrok", "none"),
        help="Public HTTPS tunnel provider (default: cloudflare, no account needed)",
    )
    parser.add_argument("--ngrok-token", default="", help="ngrok authtoken (only for --tunnel ngrok)")
    parser.add_argument("--base-id", default="v4.1-small", help="Base model id to prefetch")
    parser.add_argument(
        "--variant",
        default="standard",
        choices=("standard", "low_vram", "fast"),
        help="Model variant (standard / low_vram / fast)",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=("auto", "bf16", "fp32"),
        help="Precision mode (auto uses fp32 on T4 for v4.1-small, bf16 on L4/A100)",
    )
    parser.add_argument("--base-map", default="", help="Optional base_id=path mappings")
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="Download base model and DACVAE codec before opening the tunnel",
    )
    args = parser.parse_args(argv)

    workspace = Path(args.workspace or os.environ.get("IRODORI_COLAB_DIR") or "/content/irodori-colab").resolve()
    jobs_root = workspace / "jobs"
    cache_dir = workspace / "cache"
    bin_dir = Path("/content/bin") if Path("/content").is_dir() else workspace / "bin"

    workspace.mkdir(parents=True, exist_ok=True)
    jobs_root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    token = ensure_token(workspace, args.token)

    base_map: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in args.base_map.split(","))):
        k, _, v = entry.partition("=")
        if k.strip() and v.strip():
            base_map[k.strip()] = v.strip()

    if args.prefetch:
        prefetch_models(
            repo_dir=args.repo_dir,
            base_id=args.base_id,
            variant=args.variant,
            cache_dir=cache_dir,
            base_map=base_map,
        )

    server_script = Path(__file__).resolve().parent / "colab_server.py"
    server_cmd = [
        sys.executable,
        str(server_script),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--root",
        str(jobs_root),
        "--cache-dir",
        str(cache_dir),
        "--token",
        token,
        "--variant",
        args.variant,
        "--precision",
        args.precision,
    ]
    if args.repo_dir:
        server_cmd += ["--repo-dir", args.repo_dir]
    if args.base_map:
        server_cmd += ["--base-map", args.base_map]

    print("[server] Starting Irodori-TTS Colab inference server ...", flush=True)
    server_proc = subprocess.Popen(server_cmd, env=dict(os.environ))
    tunnel_proc = None
    ngrok_tunnel = None

    def cleanup(*_args):
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if ngrok_tunnel is not None:
            try:
                from pyngrok import ngrok

                ngrok.disconnect(ngrok_tunnel.public_url)
            except Exception:
                pass
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()

    signal.signal(signal.SIGTERM, lambda s, f: (cleanup(), sys.exit(0)))

    try:
        health = wait_for_health(args.port, timeout=60.0)
        if health is None:
            raise RuntimeError("Server failed to respond on /api/v1/health within 60 seconds.")

        if args.tunnel == "cloudflare":
            print("[tunnel] Opening Cloudflare Quick Tunnel ...", flush=True)
            public_url, tunnel_proc = start_cloudflare_tunnel(args.port, bin_dir)
        elif args.tunnel == "ngrok":
            print("[tunnel] Opening ngrok HTTPS Tunnel ...", flush=True)
            public_url, ngrok_tunnel = start_ngrok_tunnel(args.port, args.ngrok_token)
        else:
            public_url = f"http://127.0.0.1:{args.port}"

        print_banner(public_url, token, health, args.port, args.variant, args.precision)

        # Keep alive until interrupted or server exits
        while server_proc.poll() is None:
            if tunnel_proc is not None and tunnel_proc.poll() is not None:
                print("[tunnel] Cloudflare tunnel exited unexpectedly; restarting ...", flush=True)
                public_url, tunnel_proc = start_cloudflare_tunnel(args.port, bin_dir)
                print_banner(public_url, token, health, args.port, args.variant, args.precision)
            time.sleep(2.0)

        return server_proc.returncode or 0
    except KeyboardInterrupt:
        print("\n[launcher] Stopping Colab inference backend ...", flush=True)
        return 0
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
