"""
Pure business logic for turning raw model detections into safety violations.

Deliberately has zero dependency on YOLO/OpenCV/etc so it can be unit tested
in isolation and reasoned about without running any ML code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """One bounding box the model found in a frame."""

    class_name: str
    confidence: float
    # box coordinates in pixels: (x1, y1, x2, y2)
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Violation:
    """A single safety violation extracted from a frame's detections."""

    class_name: str
    confidence: float
    box: tuple[float, float, float, float]


def extract_violations(
    detections: list[Detection],
    violation_classes: list[str],
) -> list[Violation]:
    """
    Given everything the model detected in a frame, return only the boxes
    that represent a safety violation (e.g. "NO-Hardhat", "NO-Safety Vest").

    `violation_classes` is data-driven (comes from config.yaml) rather than
    hardcoded, so swapping in a differently-labeled dataset doesn't require
    touching this function.
    """
    violation_set = set(violation_classes)
    return [
        Violation(class_name=d.class_name, confidence=d.confidence, box=d.box)
        for d in detections
        if d.class_name in violation_set
    ]


def summarize_violations(violations: list[Violation]) -> str:
    """
    Human-readable one-liner for an email subject / log line, e.g.:
    "2 violations detected: NO-Hardhat (x1), NO-Safety Vest (x1)"
    """
    if not violations:
        return "No violations detected"

    counts: dict[str, int] = {}
    for v in violations:
        counts[v.class_name] = counts.get(v.class_name, 0) + 1

    parts = [f"{name} (x{count})" for name, count in sorted(counts.items())]
    return f"{len(violations)} violation(s) detected: " + ", ".join(parts)
