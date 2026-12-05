#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v nvcc >/dev/null || { echo "Install the CUDA 12.1 toolkit (nvcc) first."; exit 1; }
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo "Install FFmpeg and ffprobe first."; exit 1; }
python -m pip install 'pip<25.1' 'setuptools<70' wheel
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.1.0 torchvision==0.16.0
python -m pip install -r requirements.txt
export FORCE_CUDA=1
python -m pip install --no-build-isolation ./third_party/detectron2
python -m pip install --no-build-isolation ./mask2former/modeling/pixel_decoder/ops
python -m pip install --no-build-isolation causal-conv1d==1.4.0
python -m pip install --no-build-isolation mamba-ssm==2.2.0
python -c 'from detectron2 import _C; import MultiScaleDeformableAttention; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; from samot.predictor import Predictor'
