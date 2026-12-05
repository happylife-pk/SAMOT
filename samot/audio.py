"""Frame-aligned, pre-PCA VGGish embeddings for the SAMOT audio branch."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from avism.data.datasets.extract_audio_feat.mel_features import log_mel_spectrogram

WEIGHTS_URL = (
    "https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth"
)
WEIGHTS_SHA256 = "10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b"


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for group in [(64,), (128,), (256, 256), (512, 512)]:
            for width in group:
                layers.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU()])
                channels = width
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.embeddings = nn.Sequential(
            nn.Linear(6 * 4 * 512, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 128),
            nn.ReLU(),
        )

    def forward(self, patches):
        channels_first = self.features(patches[:, None])
        time_frequency_channels = channels_first.permute(0, 2, 3, 1).reshape(len(patches), -1)
        return self.embeddings(time_frequency_channels)


def encode_audio(wave, sample_rate, frames, weights=None):
    if sample_rate != 16000:
        import resampy
    path = (
        Path(weights)
        if weights
        else Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_URL.rsplit("/", 1)[-1]
    )
    if not path.exists() and not weights:
        import os
        from tempfile import NamedTemporaryFile

        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            torch.hub.download_url_to_file(WEIGHTS_URL, str(temp), hash_prefix=WEIGHTS_SHA256)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("The audio checkpoint does not match the published VGGish weights.")
    model = AudioEncoder().eval()
    model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    output = []
    with torch.no_grad():
        for start in range(0, frames, 16):
            batch = []
            for i in range(start, min(frames, start + 16)):
                samples = wave[i * sample_rate : (i + 1) * sample_rate]
                if len(samples) < sample_rate:
                    samples = np.pad(samples, (0, sample_rate - len(samples)))
                if sample_rate != 16000:
                    samples = resampy.resample(samples, sample_rate, 16000)
                mel = log_mel_spectrogram(
                    samples,
                    audio_sample_rate=16000,
                    log_offset=0.01,
                    window_length_secs=0.025,
                    hop_length_secs=0.010,
                    num_mel_bins=64,
                    lower_edge_hertz=125,
                    upper_edge_hertz=7500,
                )
                batch.append(mel[:96])
            output.append(model(torch.from_numpy(np.asarray(batch, dtype=np.float32))).numpy())
    return np.concatenate(output, axis=0)
