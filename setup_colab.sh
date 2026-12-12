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
echo " Irodori-TTS Google Colab Environment Setup (Inference Only)"
echo "================================================================"

"$PYTHON" - <<'PY'
import torch
print(f"Python / PyTorch : {torch.__version__}")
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
"$PYTHON" -m pip install -q --upgrade "fastapi>=0.110" "python-multipart>=0.0.9" "uvicorn>=0.29"

echo "[2/3] Installing inference dependencies (preserving Colab CUDA PyTorch)..."
"$PYTHON" -m pip install -q \
  "peft>=0.18.0" \
  "safetensors>=0.7.0" \
  "soundfile>=0.12.0" \
  "sentencepiece>=0.1.99,<0.2" \
  "huggingface-hub>=0.34.0" \
  "pyyaml>=6.0" \
  "tqdm>=4.67.3"

# Check transformers version (Irodori-TTS requires transformers >= 5.x or compatible tokenizer)
"$PYTHON" - <<'PY' || "$PYTHON" -m pip install -q "transformers>=5.12.1,<6"
import importlib.metadata
ver = importlib.metadata.version("transformers")
major = int(ver.split(".")[0])
print(f"transformers     : {ver}")
raise SystemExit(0 if major >= 5 else 1)
PY

echo "[3/3] Installing DACVAE audio codec (--no-deps so CUDA PyTorch is untouched)..."
if ! "$PYTHON" -c "import dacvae" >/dev/null 2>&1; then
  "$PYTHON" -m pip install -q --no-deps "git+https://github.com/facebookresearch/dacvae"
fi

if [[ "$INSTALL_QUANTIZED" -eq 1 ]]; then
  echo "[opt] Installing torchao for int8 low_vram quantized checkpoints..."
  "$PYTHON" -m pip install -q --no-deps "torchao>=0.16.0,<0.17.0"
fi

echo
echo "Verifying CUDA PyTorch is still intact..."
"$PYTHON" - <<'PY'
import importlib.util, torch
assert torch.cuda.is_available() or True
required = ["torch", "torchaudio", "transformers", "peft", "safetensors", "soundfile", "dacvae", "fastapi", "multipart", "uvicorn"]
missing = [m for m in required if importlib.util.find_spec(m) is None]
print(f"PyTorch : {torch.__version__} (CUDA={torch.cuda.is_available()})")
if missing:
    print(f"MISSING : {', '.join(missing)}")
    raise SystemExit(1)
print("All inference dependencies are ready!")
PY
