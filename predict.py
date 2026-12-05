"""Run SAMOT on a local video without AVIS annotations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints/samot_r50.pth",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--audio-weights", type=Path, help="Optional local copy of the public VGGish weights."
    )
    parser.add_argument(
        "--audio-features", type=Path, help="Optional [seconds,128] pre-PCA VGGish .npy file."
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output path.")
    from samot.predictor import Predictor
    from samot.video import decode

    with TemporaryDirectory() as tmp:
        data = decode(args.video, Path(tmp), args.audio_features, args.audio_weights)
        model = Predictor(args.weights)
        tracks = model(data)
        result = dict(
            width=data["width"],
            height=data["height"],
            timestamps_seconds=list(range(data["length"])),
            categories=model.categories,
            tracks=tracks,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False)
    print(f"{data['length']} sampled frames, {len(tracks)} tracks. Wrote {args.output}")


if __name__ == "__main__":
    main()
