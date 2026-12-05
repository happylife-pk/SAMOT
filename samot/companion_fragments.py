"""Fixed validation-selected mask-fragment rule for SAMOT prediction exports.

No ground truth, class-specific exception, confidence-threshold change, or
track-score ranking is used. Every class retains its largest positive mask in
each frame. The fixed parameters were selected on validation before new test
outputs were read; see fragment_fixed_selection_before_test.json.
"""
import collections
import numpy as np
from pycocotools import mask as mask_util
from .empty_output import canonicalize_prediction_rows, verify_invariants

RELATIVE_AREA_LIMIT = 0.005
IMAGE_AREA_LIMIT = 0.001
RULE_VERSION = 'same_class_companion_fragment_r005_frame001_v1'


def _area(segment):
    return int(mask_util.area(segment)) if segment is not None else 0


def _union_area(segments):
    nonempty = [s for s in segments if s is not None and _area(s) > 0]
    return int(mask_util.area(mask_util.merge(nonempty))) if nonempty else 0


def postprocess_with_report(rows):
    """Return fresh prediction rows and prediction-only invariant evidence."""
    # Validate input format before doing work; do not use this early normalized
    # copy because the report tracks the final normalization separately.
    canonicalize_prediction_rows(rows)
    result = [dict(row, segmentations=list(row['segmentations'])) for row in rows]
    groups = collections.defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['video_id']].append(index)
    zeros, changes, changed_frames = {}, [], set()
    instance_pixels_removed = union_pixels_removed = 0
    empty_frame_indices = {}
    for video, indices in groups.items():
        frames = len(rows[indices[0]]['segmentations'])
        before = np.array([[_area(s) for s in rows[index]['segmentations']] for index in indices])
        after = before.copy()
        for frame in range(frames):
            classes = collections.defaultdict(list)
            for local, index in enumerate(indices):
                if before[local, frame] > 0:
                    classes[rows[index]['category_id']].append((local, index))
            for category, members in classes.items():
                largest = max(before[local, frame] for local, index in members)
                for local, index in members:
                    area = int(before[local, frame])
                    segment = rows[index]['segmentations'][frame]
                    size = tuple(segment['size'])
                    image_area = int(size[0]) * int(size[1])
                    if area <= largest * RELATIVE_AREA_LIMIT and area <= image_area * IMAGE_AREA_LIMIT:
                        assert area < largest
                        if size not in zeros:
                            zero = mask_util.encode(np.zeros(size, dtype=np.uint8, order='F'))
                            zero['counts'] = zero['counts'].decode('utf-8')
                            zeros[size] = zero
                        result[index]['segmentations'][frame] = zeros[size]
                        after[local, frame] = 0
                        changes.append(dict(video_id=video, frame=frame, source_track_index=index,
                            category_id=category, old_area=area, new_area=0,
                            largest_same_class_area=int(largest), image_area=image_area,
                            original_score=rows[index]['score']))
                        changed_frames.add((video, frame))
                        instance_pixels_removed += area
            if (video, frame) in changed_frames:
                union_pixels_removed += _union_area([rows[index]['segmentations'][frame] for index in indices])
                union_pixels_removed -= _union_area([result[index]['segmentations'][frame] for index in indices])
        before_empty = (before == 0).all(axis=0)
        after_empty = (after == 0).all(axis=0)
        assert np.array_equal(before_empty, after_empty), 'Whole-frame physical emptiness must not change'
        empty_frame_indices[str(video)] = np.where(after_empty)[0].tolist()
    changed_positions = {(c['source_track_index'], c['frame']) for c in changes}
    for index, (old, new) in enumerate(zip(rows, result)):
        assert {k:v for k,v in old.items() if k != 'segmentations'} == {k:v for k,v in new.items() if k != 'segmentations'}
        for frame, (a, b) in enumerate(zip(old['segmentations'], new['segmentations'])):
            if (index, frame) in changed_positions:
                assert _area(a) > 0 and _area(b) == 0
            else:
                assert a == b
    final = canonicalize_prediction_rows(result)
    normalization = verify_invariants(result, final)
    report = dict(rule_version=RULE_VERSION, relative_area_limit=RELATIVE_AREA_LIMIT,
        image_area_limit=IMAGE_AREA_LIMIT, track_count=len(rows),
        suppressed_track_frames=len(changes), affected_video_frames=len(changed_frames),
        affected_videos=len({v for v,t in changed_frames}), removed_instance_pixels=instance_pixels_removed,
        removed_union_pixels=union_pixels_removed,
        suppressed_by_category=dict(collections.Counter(c['category_id'] for c in changes)),
        exact_physical_empty_frame_sets_unchanged=True,
        scores_classes_track_order_unchanged=True, transform_uses_ground_truth=False,
        confidence_threshold_changed=False, changes=changes,
        physical_empty_frame_indices=empty_frame_indices, empty_normalization=normalization)
    return final, report


def postprocess_prediction_rows(rows):
    """Export pipeline entry point returning only the fixed prediction rows."""
    return postprocess_with_report(rows)[0]
