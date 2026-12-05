# SAMOT

**State-Aware Step Modulation and Optimal Transport Matching for Audio-Visual Instance Segmentation**  
ACM Multimedia 2026

SAMOT identifies, segments, and tracks sounding objects in video. It uses audio and visual cues to adapt the temporal state update and optimal transport to align object and audio features.

[Paper](https://arxiv.org/abs/2608.08147) · [Project repository](https://github.com/happylife-pk/SAMOT)

## Quick start

Use Linux x86-64 with an NVIDIA GPU, the CUDA 12.1 toolkit (including `nvcc`), a C++ compiler and FFmpeg. Both `ffmpeg` and `ffprobe` must be on your path. Download the [release with weights](https://github.com/happylife-pk/SAMOT/releases/download/v1.0.0/SAMOT.zip), install the dependencies, then run on your video.

```bash
curl -fL --retry 3 -o SAMOT.zip https://github.com/happylife-pk/SAMOT/releases/download/v1.0.0/SAMOT.zip
unzip -q SAMOT.zip
cd SAMOT
conda create -n samot python=3.8 -y
conda activate samot
bash install.sh
python predict.py --video /path/to/input.mp4 --output tracks.json
```

### Use a source checkout

From the root of a source checkout, download the [ResNet-50 weights](https://github.com/happylife-pk/SAMOT/releases/download/v1.0.0/samot_r50.pth) and use the same predictor.

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/samot_r50.pth https://github.com/happylife-pk/SAMOT/releases/download/v1.0.0/samot_r50.pth
python predict.py --weights checkpoints/samot_r50.pth --video /path/to/input.mp4 --output tracks.json
```

SAMOT samples one frame per second and extracts a 128-dimensional VGGish embedding from the aligned audio. The first run downloads the audio encoder to the PyTorch cache. With an offline copy, pass `--audio-weights /path/to/vggish-10086976.pth`. To use precomputed embeddings, pass `--audio-features features.npy` with one row per sampled frame. A clip with no audio stream uses a silent waveform.

The JSON contains timestamps in seconds, the AVIS category names, and one entry per predicted track. Each track has a class ID, a confidence score and one COCO run-length encoded mask per timestamp. A missing mask is represented by `null`. To recover a binary mask, pass the non-null segmentation to `pycocotools.mask.decode`.

## AVISeg

Obtain the images, annotations and aligned audio features from the [AVIS dataset instructions](https://github.com/ruohaoguo/avis#datasets). Place `train.json`, `val.json` and `test.json` at the dataset root. Each split contains `JPEGImages/<video>/` and `FEATAudios/<video>.npy`. To generate predictions and compute the official metrics on a complete split, run

```bash
python evaluate.py --datasets /path/to/AVISeg --split val --output output/val
python evaluate.py --datasets /path/to/AVISeg --split test --output output/test
```

Each command writes the AVIS predictions and a `metrics.json` file. To read FSLA, HOTA and mAP for the test split, run

```bash
python -c "import json; m=json.load(open('output/test/metrics.json')); print('FSLA', m['FA'], 'HOTA', m['HOTA'], 'mAP', m['AP_all'])"
```

## Training

Start a new training run with the [public R50 COCO initialization from AVIS](https://github.com/ruohaoguo/avis#pretrained-backbones). The default optimizer schedule is in `configs/train_r50.yaml`. Use `--resume` with the same output directory to continue a run.

```bash
python train.py --datasets /path/to/AVISeg --init /path/to/R50_COCO.pth --output output/train
```

## Acknowledgments

SAMOT builds on AVIS, Detectron2, Mask2Former, VITA and Mamba. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license information.

SAMOT is released under the [MIT License](LICENSE).

## Citation

See the [BibTeX entry](CITATION.bib).
