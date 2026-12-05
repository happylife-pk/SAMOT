"""Combine the native rows for one video, independently of every other input video."""
from .contour_rule import contours, primary_raw
from .native360_boundary_rule import postprocess_with_report


RECIPE = "majority_band3"


def combine_video(low, mid, high):
    video_ids = {r["video_id"] for rows in (low, mid, high) for r in rows}
    if len(video_ids) > 1:
        raise ValueError("Provide the three predictions from the same video")
    candidates, _ = contours(low, primary_raw(low, mid), mid, high, [RECIPE])
    return postprocess_with_report(candidates[RECIPE])[0]
