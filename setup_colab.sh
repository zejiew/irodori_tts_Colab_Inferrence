#!/usr/bin/env bash
# Install only the missing inference & web dependencies on Google Colab
# WITHOUT touching or overwriting Colab's preinstalled CUDA PyTorch!
#
# Usage:
#   bash setup_colab.sh
#   bash setup_colab.sh --quantized   # also install torchao for low_vram int8 models
set -euo pipefail

INSTALL_QUANTIZED=0
for arg in "$@"; do
  case "$arg" in
    --quantized) INSTALL_QUANTIZED=1 ;;
  esac
done

PYTHON="${PYTHON:-python3}"

echo "================================================================"
echo " Irodori-TTS Google Colab Setup (Inference + LoRA Training)"
echo "================================================================"

"$PYTHON" - <<'PY'
import sys, torch
print(f"Python           : {sys.version.split()[0]}")
print(f"PyTorch          : {torch.__version__}")
print(f"CUDA available   : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    bf16_mode = "native bf16" if major >= 8 else "emulated bf16 (auto will use fp32 for v4.1-small)"
    print(f"GPU              : {name} ({vram:.1f} GiB, sm_{major}{minor}, {bf16_mode})")
else:
    print("WARNING: CUDA is NOT available! Go to Runtime -> Change runtime type -> GPU (T4/L4/A100).")
PY

echo
echo "[1/3] Installing cloud web API dependencies (fastapi, uvicorn, python-multipart)..."
"$PYTHON" -m pip install --no-cache-dir --upgrade "fastapi>=0.110" "python-multipart>=0.0.9" "uvicorn>=0.29"

echo
echo "[2/3] Checking & installing missing inference dependencies (Python 3.10-3.13 compatible)..."
"$PYTHON" - <<'PY'
import importlib.util
import subprocess
import sys

# Only install packages that are missing so we never downgrade/break Colab's
# preinstalled CUDA torch, transformers, or sentencepiece (cp313 wheels).
wanted = [
    ("peft", "peft>=0.14.0"),
    ("safetensors", "safetensors>=0.4.0"),
    ("soundfile", "soundfile>=0.12.0"),
    ("sentencepiece", "sentencepiece>=0.1.99"),
    ("huggingface_hub", "huggingface-hub>=0.26.0"),
    ("transformers", "transformers>=4.45.0,<6"),
    ("yaml", "pyyaml>=6.0"),
    ("tqdm", "tqdm>=4.66.0"),
    ("einops", "einops>=0.7.0"),
    ("torchdata", "torchdata>=0.11.0"),
    ("datasets", "datasets>=3.0.0"),
    ("wandb", "wandb>=0.17.0"),
]

missing = [spec for mod, spec in wanted if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing missing packages:", ", ".join(missing), flush=True)
    import tempfile, pathlib
    cfile = tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt")
    for pkg in ("torch", "torchaudio", "torchvision"):
        try:
            cfile.write(f"{pkg}=={importlib.metadata.version(pkg)}\n")
        except importlib.metadata.PackageNotFoundError:
            pass
    cfile.close()
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", cfile.name, *missing])
    finally:
        pathlib.Path(cfile.name).unlink(missing_ok=True)
else:
    print("All base inference & training packages are already installed.", flush=True)
PY

echo
echo "[3/3] Installing DACVAE audio codec (with deps, pinning Colab's CUDA PyTorch)..."
if ! "$PYTHON" -c "from dacvae import DACVAE" >/dev/null 2>&1; then
  CONSTRAINT_FILE="$(mktemp)"
  "$PYTHON" - <<'PY' > "$CONSTRAINT_FILE"
import importlib.metadata
for pkg in ("torch", "torchaudio", "torchvision"):
    try:
        print(f"{pkg}=={importlib.metadata.version(pkg)}")
    except importlib.metadata.PackageNotFoundError:
        pass
PY
  "$PYTHON" -m pip install --no-cache-dir -c "$CONSTRAINT_FILE" "git+https://github.com/facebookresearch/dacvae"
  rm -f "$CONSTRAINT_FILE"
fi

if [[ "$INSTALL_QUANTIZED" -eq 1 ]]; then
  echo
  echo "[opt] Installing torchao for int8 low_vram quantized checkpoints..."
  "$PYTHON" -m pip install --no-cache-dir --no-deps "torchao"
fi

echo
echo "Verifying environment..."
"$PYTHON" - <<'PY'
import importlib.util, torch
required = [
    "torch",
    "torchaudio",
    "transformers",
    "peft",
    "torchdata",
    "datasets",
    "safetensors",
    "soundfile",
    "dacvae",
    "fastapi",
    "multipart",
    "uvicorn",
]
missing = [m for m in required if importlib.util.find_spec(m) is None]
print(f"PyTorch : {torch.__version__} (CUDA={torch.cuda.is_available()})")
if missing:
    print(f"MISSING : {', '.join(missing)}")
    raise SystemExit(1)
from dacvae import DACVAE  # noqa: F401
print("DACVAE  : ok")
print("All inference dependencies are ready!")
PY
