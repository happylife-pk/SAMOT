# SAMOT

**State-Aware Step Modulation and Optimal Transport Matching for Audio-Visual Instance Segmentation**  
ACM Multimedia 2026

SAMOT segments and tracks sounding objects in video.

[Model weights](https://github.com/happylife-pk/SAMOT/releases/download/v1.0.1/samot_r50.pth) · [Code and weights together](https://github.com/happylife-pk/SAMOT/releases/download/v1.0.1/SAMOT.zip) · [Run your own video](#run-your-own-video) · [Reproduce the metrics](#aviseg-evaluation) · [Paper](https://arxiv.org/abs/2608.08147)

## Installation

Use Linux x86-64 with an NVIDIA GPU, the CUDA 12.1 toolkit (including `nvcc`), a C++ compiler, Conda, and FFmpeg with `ffprobe`. The commands below were tested with Python 3.8 on an RTX 4090.

Download the bundle to get the code and `checkpoints/samot_r50.pth` together.

```bash
curl -fL --retry 3 -o SAMOT.zip https://github.com/happylife-pk/SAMOT/releases/download/v1.0.1/SAMOT.zip
unzip -q SAMOT.zip
cd SAMOT
```

If you prefer Git, use the following commands to get the same release.

```bash
git clone --branch v1.0.1 --depth 1 https://github.com/happylife-pk/SAMOT.git
cd SAMOT
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/samot_r50.pth https://github.com/happylife-pk/SAMOT/releases/download/v1.0.1/samot_r50.pth
```

After either download, install from the repository root.

```bash
conda create -n samot python=3.8 -y
conda activate samot
bash install.sh
```

## Run your own video

Pass a local video file and a new output filename. The command uses the bundled model and works without AVISeg data or annotations.

```bash
python predict.py --video /path/to/input.mp4 --output tracks.json
```

SAMOT samples one frame per second and extracts an aligned VGGish audio embedding. The first run downloads the audio encoder to the PyTorch cache. For offline use, download the [VGGish weights](https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth) in advance and pass `--audio-weights /path/to/vggish-10086976.pth`. A video with no audio stream uses a silent waveform. To supply precomputed embeddings, pass `--audio-features features.npy` with one 128-dimensional row per sampled frame.

`tracks.json` contains the timestamps, category names and predicted tracks. Each track has a category ID, a confidence score and one COCO run-length encoded mask per timestamp. A missing mask is `null`. Use `pycocotools.mask.decode` on a non-null mask to recover its binary image.

## AVISeg evaluation

These results were measured with the released ResNet-50 checkpoint, the installation above and the official AVIS evaluator.

| Split | Videos | FSLA | HOTA | mAP |
|---|---:|---:|---:|---:|
| Validation | 105 | 45.18 | 64.07 | 41.84 |
| Test | 205 | 50.06 | 68.78 | 47.70 |

Download the frames, annotations and aligned audio features from the [AVIS dataset instructions](https://github.com/ruohaoguo/avis#datasets). Pass the directory containing the JSON file for the split you want to evaluate. For the test split, its layout is

```text
AVISeg/
├── test.json
└── test/
    ├── JPEGImages/<video>/<frame>.jpg
    └── FEATAudios/<video>.npy
```

For validation, use `val.json`, `val/JPEGImages/` and `val/FEATAudios/` in the same layout. From the repository root, run either command with a fresh output directory.

```bash
python evaluate.py --datasets /path/to/AVISeg --split test --output output/test
python evaluate.py --datasets /path/to/AVISeg --split val --output output/val
```

Each run writes its predictions to `results/model_final/results.json` under the output directory and the official scores to `metrics.json`. Print the three test scores with

```bash
python -c "import json; m=json.load(open('output/test/metrics.json')); print('FSLA %.2f  HOTA %.2f  mAP %.2f' % (m['FA'], m['HOTA'], m['AP_all']))"
```

## Training

To start a training run, prepare the training and validation splits and download the [ResNet-50 COCO initialization provided by AVIS](https://github.com/ruohaoguo/avis#pretrained-backbones). The optimizer schedule is in `configs/train_r50.yaml`. Use `--resume` with the same output directory to continue a run.

```bash
python train.py --datasets /path/to/AVISeg --init /path/to/R50_COCO.pth --output output/train
```

## Acknowledgments and license

SAMOT builds on AVIS, Detectron2, Mask2Former, VITA and Mamba. See the [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license information. SAMOT is released under the [MIT License](LICENSE).

## Citation

See the [BibTeX entry](CITATION.bib).
