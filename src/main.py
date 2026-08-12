"""
CLI entry point. Wires detector -> rules -> alert_manager together and shows
a live annotated view.

Usage:
    python -m src.main --source 0              # webcam
    python -m src.main --source path/to/vid.mp4 # video file
    python -m src.main --source path/to/vid.mp4 --no-display  # headless
"""

import argparse
import os
import sys
import time

import cv2
import yaml
from dotenv import load_dotenv

from src.alert_manager import AlertManager
from src.detector import PPEDetector
from src.ppe_rules import extract_violations

VIOLATION_COLOR = (0, 0, 255)  # red, BGR
COMPLIANT_COLOR = (0, 200, 0)  # green, BGR


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_source(raw: str):
    """--source 0 means webcam index 0; anything else is treated as a file path."""
    return int(raw) if raw.isdigit() else raw


def draw_detections(frame, detections, violation_class_names: set[str]) -> None:
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.box)
        is_violation = det.class_name in violation_class_names
        color = VIOLATION_COLOR if is_violation else COMPLIANT_COLOR
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, label, (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
        )


def build_alert_manager(config: dict, fps: float) -> AlertManager | None:
    load_dotenv()
    sender_email = os.getenv("EMAIL_ADDRESS")
    app_password = os.getenv("EMAIL_APP_PASSWORD")
    employer_email = os.getenv("EMPLOYER_EMAIL")

    if not all([sender_email, app_password, employer_email]):
        print(
            "[main] Email credentials not fully configured in .env -- "
            "violations will still be detected and logged, but no emails "
            "will be sent. Copy .env.example to .env and fill it in to "
            "enable alerts."
        )
        return None

    alerting_cfg = config["alerting"]
    return AlertManager(
        fps=fps,
        pre_roll_seconds=alerting_cfg["pre_roll_seconds"],
        post_roll_seconds=alerting_cfg["post_roll_seconds"],
        cooldown_seconds=alerting_cfg["cooldown_seconds"],
        clip_output_dir=config["video"]["clip_output_dir"],
        employer_email=employer_email,
        sender_email=sender_email,
        sender_app_password=app_password,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Construction site PPE detector")
    parser.add_argument(
        "--source", default=None,
        help="Webcam index (e.g. 0) or path to a video file. Defaults to config.yaml's video.default_source.",
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to config.yaml",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run headless (no cv2.imshow window) -- useful for servers/CI.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    source = parse_source(args.source) if args.source is not None else config["video"]["default_source"]

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[main] Could not open video source: {source}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:  # nan/0 guard -- common for webcams
        fps = 30.0

    model_cfg = config["model"]
    detector = PPEDetector(
        weights_path=model_cfg["weights_path"],
        confidence_threshold=model_cfg["confidence_threshold"],
    )
    violation_classes = set(config["detection"]["violation_classes"])
    alert_manager = build_alert_manager(config, fps)

    print(f"[main] Source: {source} | fps: {fps:.1f} | violation classes: {sorted(violation_classes)}")
    print("[main] Press 'q' in the video window to quit." if not args.no_display else "[main] Running headless. Ctrl+C to quit.")

    # Pace playback to the source's real fps -- otherwise, whenever
    # detection runs faster than the video's native frame rate (common on
    # video files, since a live camera already paces itself via blocking
    # reads), the window plays back sped up instead of in real time.
    frame_interval = 1.0 / fps

    try:
        while True:
            frame_start = time.perf_counter()

            ok, frame = cap.read()
            if not ok:
                print("[main] End of stream / could not read frame.")
                break

            detections = detector.detect(frame)
            violations = extract_violations(detections, list(violation_classes))

            if alert_manager is not None:
                alert_manager.process_frame(frame, violations)

            if not args.no_display:
                draw_detections(frame, detections, violation_classes)
                cv2.imshow("Construction Site PPE Detection", frame)

            elapsed = time.perf_counter() - frame_start
            remaining_ms = max(1, int((frame_interval - elapsed) * 1000))

            if not args.no_display:
                if cv2.waitKey(remaining_ms) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(max(0.0, frame_interval - elapsed))
    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
