"""Train on AVISeg from a user-supplied public COCO initialization."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Detectron2 KEY VALUE overrides.")
    args = parser.parse_args()
    os.environ["SAMOT_DATASETS"] = str(args.datasets.resolve(strict=True))
    from detectron2.engine import default_setup
    from samot.predictor import model_config
    from samot.trainer_base import Trainer

    cfg = model_config(Path(__file__).resolve().parent / "configs/train_r50.yaml")
    cfg.MODEL.WEIGHTS = str(args.init.resolve(strict=True))
    cfg.OUTPUT_DIR = str(args.output.resolve())
    cfg.merge_from_list(args.opts)
    cfg.DATASETS.TRAIN = ("avis_train",)
    cfg.DATASETS.TEST = ("avis_val",)
    cfg["eval_only"] = False
    cfg.freeze()
    default_setup(cfg, args)
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
