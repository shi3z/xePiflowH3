#!/bin/bash
# Reproduce the environment: ComfyUI + ComfyUI-piFlow + PyTorch XPU venv + pi-H3 weights + our custom nodes.
# Needs: git, uv, hf (huggingface_hub CLI), an Intel Arc GPU with a working Level Zero driver. ~70 GB free disk.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=${XEPI_ROOT:-/data/xepiflow}; mkdir -p "$ROOT"; cd "$ROOT"
[ -d ComfyUI ] || git clone https://github.com/comfyanonymous/ComfyUI.git
git -C ComfyUI checkout -q ${COMFYUI_REV:-237920dcc}
[ -d ComfyUI/custom_nodes/ComfyUI-piFlow ] || git clone https://github.com/Lakonik/ComfyUI-piFlow.git ComfyUI/custom_nodes/ComfyUI-piFlow
git -C ComfyUI/custom_nodes/ComfyUI-piFlow checkout -q ${PIFLOW_REV:-f259c78}
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
grep -v -E '^(torch|torchaudio|torchvision)\b' ComfyUI/requirements.txt > req.txt
uv pip install --python .venv/bin/python -r req.txt
M=ComfyUI/models
hf download Lakonik/pi-H3 pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors --local-dir $M/loras
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors --local-dir $ROOT/dl
for d in diffusion_models vae text_encoders; do mkdir -p $M/$d; mv -n $ROOT/dl/$d/*.safetensors $M/$d/; done
cp "$HERE"/custom_nodes/*.py ComfyUI/custom_nodes/
echo "done. Start: XPU_INT8=1 $HERE/restart.sh ; run: $ROOT/.venv/bin/python $HERE/run_pih3.py demo 864 480 124 1"
