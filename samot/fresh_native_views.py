"""Three independent raw-video forwards with one SAMOT model and native 512 logit evidence."""
import copy
import torch
from avism import AVISDatasetMapper
from avism.data.avis_eval import instances_to_coco_json_video
from .native_logit_boundary import MaskEvidence


class NativeViews:
    def __init__(self, cfg, model):
        self.model = model
        self.mappers = []
        for edge in (360, 448, 512):
            conf = cfg.clone()
            conf.defrost()
            conf.INPUT.MIN_SIZE_TEST = edge
            conf.freeze()
            self.mappers.append(AVISDatasetMapper(conf, is_train=False))
        self.namespace = vars(model)
        self.original = {k: self.namespace[k] for k in ("_roi_consume", "_roi_finish")}
        self.evidence = MaskEvidence(model)
        self.capture = {"_roi_consume": self.evidence.consume, "_roi_finish": self.evidence.finish}
        self.namespace.update(self.original)

    @torch.no_grad()
    def __call__(self, video, class_ids):
        metadata = {k: video[k] for k in ("video_id", "height", "width", "length", "file_names", "audio")}
        views = []
        for i, mapper in enumerate(self.mappers):
            sample = mapper(copy.deepcopy(metadata))
            assert list(sample["frame_idx"]) == list(range(video["length"]))
            if i == 2:
                self.namespace.update(self.capture)
            try:
                output = self.model([sample])
                if i == 2:
                    bands = self.evidence.collect(output, next(self.model.parameters()).device)
                rows = instances_to_coco_json_video([sample], output)
                for row in rows:
                    row["category_id"] = class_ids[row["category_id"]]
                views.append(rows)
            finally:
                self.namespace.update(self.original)
            del output, sample
        return views, bands
