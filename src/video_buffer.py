"""
Rolling buffer of recent video frames.

We keep the last N seconds of frames in memory at all times. When a
violation is detected, alert_manager.py grabs a copy of this buffer (the
"pre-roll") so the evidence clip shows what led up to the violation, not
just the single moment it was caught.
"""

from collections import deque


class VideoBuffer:
    def __init__(self, fps: float, seconds: float):
        max_frames = max(1, int(fps * seconds))
        self._frames: deque = deque(maxlen=max_frames)

    def add(self, frame) -> None:
        # Store a copy -- the caller may reuse/overwrite its frame buffer.
        self._frames.append(frame.copy())

    def snapshot(self) -> list:
        """Return a plain list copy of everything currently buffered."""
        return list(self._frames)

    def __len__(self) -> int:
        return len(self._frames)
