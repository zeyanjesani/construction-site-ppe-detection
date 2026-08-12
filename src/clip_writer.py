"""
Writes a list of in-memory frames out to an .mp4 file on disk, so it can be
attached to the alert email as evidence.
"""

import os
from datetime import datetime

import cv2


def write_clip(frames: list, fps: float, output_dir: str, violation_label: str) -> str:
    """
    Write `frames` (BGR numpy arrays, all the same size) to an .mp4 file.
    Returns the path to the written file.
    """
    if not frames:
        raise ValueError("Cannot write a clip with zero frames")

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = violation_label.replace(" ", "_").replace("/", "_")
    output_path = os.path.join(output_dir, f"{safe_label}_{timestamp}.mp4")

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    return output_path
