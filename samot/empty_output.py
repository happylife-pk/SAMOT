"""Preserve binary masks while representing wholly empty video frames as absent.

The frozen AVIS scorer indexes full per-frame track lists. To retain that
contract, this module never removes an individual track from a retained frame:
each frame keeps every original RLE, or every track has ``None`` for that frame.
No ground truth, score threshold, class, or learned decision enters the rule.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from pycocotools import mask as mask_util


def _area(segment):
    if segment is None:
        return 0
    if not isinstance(segment, dict) or set(('size', 'counts')) - set(segment):
        raise ValueError('Expected a COCO RLE dictionary or None')
    area = mask_util.area(segment)
    if getattr(area, 'ndim', 0) != 0:
        raise ValueError('Expected exactly one two-dimensional frame mask')
    return int(area)


def canonicalize_prediction_rows(rows):
    """Return new rows, retaining scores/classes/order and all nonempty masks.

    Input is the historical all-RLE format or this module's all-or-none frame
    output. Partial per-track absence is rejected because it violates the
    frozen scorer's indexing contract; callers must not silently fabricate RLEs.
    Existing rows and their segment lists are never mutated.
    """
    groups = collections.defaultdict(list)
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or 'video_id' not in row or 'segmentations' not in row:
            raise ValueError('Each prediction must have video_id and segmentations')
        segments = row['segmentations']
        if not isinstance(segments, list):
            raise ValueError('segmentations must be a list in video frame order')
        groups[row['video_id']].append(index)
        result.append(dict(row, segmentations=list(segments)))
    for video_id, indices in groups.items():
        lengths = {len(rows[index]['segmentations']) for index in indices}
        if len(lengths) != 1:
            raise ValueError('Inconsistent frame counts within video %r' % video_id)
        for frame in range(next(iter(lengths))):
            segments = [rows[index]['segmentations'][frame] for index in indices]
            absent = [segment is None for segment in segments]
            if any(absent) and not all(absent):
                raise ValueError('Partial per-track None at video %r frame %d is not supported by the frozen scorer' % (video_id, frame))
            if all(_area(segment) == 0 for segment in segments):
                for index in indices:
                    result[index]['segmentations'][frame] = None
    return result


def verify_invariants(before, after):
    """Check exact metadata, positive masks, pixel areas, and frame-list shape."""
    if len(before) != len(after):
        raise AssertionError('Track count changed')
    converted = positive = unchanged = 0
    groups = collections.defaultdict(list)
    for index, (old, new) in enumerate(zip(before, after)):
        if {k:v for k,v in old.items() if k != 'segmentations'} != {k:v for k,v in new.items() if k != 'segmentations'}:
            raise AssertionError('Score, class, identity, order, or metadata changed')
        if len(old['segmentations']) != len(new['segmentations']):
            raise AssertionError('Frame count changed')
        groups[new['video_id']].append(index)
        for a, b in zip(old['segmentations'], new['segmentations']):
            area_a, area_b = _area(a), _area(b)
            if area_a != area_b:
                raise AssertionError('Binary mask area changed')
            if area_a > 0:
                if a != b:
                    raise AssertionError('Positive RLE bytes changed')
                positive += 1
            if a is not None and b is None:
                converted += 1
            elif a == b:
                unchanged += 1
            else:
                raise AssertionError('Only zero-area RLE to None is permitted')
    empty_frames = 0
    for indices in groups.values():
        for frame in range(len(after[indices[0]]['segmentations'])):
            segments = [after[index]['segmentations'][frame] for index in indices]
            absent = [segment is None for segment in segments]
            if any(absent) != all(absent):
                raise AssertionError('Partial per-track absence introduced')
            empty_frames += int(all(absent))
    return dict(track_count=len(before), frame_count_in_videos_with_tracks=sum(len(after[idx[0]]['segmentations']) for idx in groups.values()),
        zero_area_rles_to_none=converted, positive_rles_unchanged=positive, unchanged_segments=unchanged,
        canonical_empty_frames_in_videos_with_tracks=empty_frames,
        exact_pixel_areas=True, exact_positive_rle=True, exact_metadata_and_order=True,
        no_partial_frame_holes=True, transform_uses_ground_truth=False, thresholds_added=0)
