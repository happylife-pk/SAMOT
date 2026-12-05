from pathlib import Path

import torch
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config

from avism import add_avism_config
from avism.data.datasets.avis import _get_avis_instances_meta
from mask2former import add_maskformer2_config
from .apply_native_contour import combine_video
from .fresh_native_views import NativeViews
from .native360_boundary_rule import postprocess_with_report
from .native_logit_boundary import apply_evidence
from .native_rank_rule import adjust
from .object_extent_consensus import repair

ROOT = Path(__file__).resolve().parents[1]


def model_config(config_path=ROOT / "configs/samot_r50.yaml"):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_avism_config(cfg)
    cfg.set_new_allowed(True)
    cfg.merge_from_file(str(config_path))
    cfg.set_new_allowed(False)
    return cfg


class Predictor:
    """One CUDA model per predictor. Input is an ordered clip with aligned audio."""

    def __init__(self, checkpoint, config_path=ROOT / "configs/samot_r50.yaml"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "SAMOT needs CUDA for its selective scan and deformable attention operators."
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        cfg = model_config(config_path)
        cfg["eval_only"] = True
        cfg.freeze()
        model = build_model(cfg)
        # The released archive carries numeric calibration coefficients alongside the tensors.
        saved = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        self.calibration = saved.get("samot_scale_quality")
        model.eval()
        self.views = NativeViews(cfg, model)
        metadata = _get_avis_instances_meta()
        ids = metadata["thing_dataset_id_to_contiguous_id"]
        self.class_ids = {v: k for k, v in ids.items()}
        self.categories = {k: metadata["thing_classes"][v] for k, v in ids.items()}

    @torch.no_grad()
    def __call__(self, record):
        (low, mid, high), bands = self.views(record, self.class_ids)
        contours = combine_video(low, mid, high)
        margins, _ = apply_evidence(low, contours, mid, high, bands)
        geometry, _ = repair(low, margins["corroborated_fringe"], [mid, high])
        if self.calibration is None:
            return geometry
        return adjust(postprocess_with_report(low)[0], mid, geometry, self.calibration)
