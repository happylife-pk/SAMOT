"""Generate predictions for a complete AVIS split and score them with the official evaluator."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True, type=Path)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints/samot_r50.pth",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = args.datasets.resolve(strict=True)
    annotation = (data / (args.split + ".json")).resolve(strict=True)
    os.environ["SAMOT_DATASETS"] = str(data)
    from samot.predictor import Predictor
    from samot.score import eval_track
    from detectron2.data import DatasetCatalog

    out = args.output.resolve()
    folder = out / "results/model_final"
    model = Predictor(args.weights)
    dataset = DatasetCatalog.get("avis_" + args.split)
    folder.mkdir(parents=True, exist_ok=False)
    tracks = []
    for index, video in enumerate(dataset, 1):
        tracks.extend(model(video))
        print(f"{index}/{len(dataset)}", flush=True)
    (folder / "results.json").write_text(json.dumps(tracks, allow_nan=False), encoding="utf8")
    previous = Path.cwd()
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "datasets").mkdir()
        try:
            os.chdir(tmp)
            result = eval_track(str(out / "results"), str(annotation))["AVIS"]["model_final"]
        finally:
            os.chdir(previous)

    def number(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, default=number, allow_nan=False), encoding="utf8"
    )
    print({k: result[k] for k in ("FA", "HOTA", "AP_all")})


if __name__ == "__main__":
    main()
