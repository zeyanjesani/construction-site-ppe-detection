"""
Orchestrates the "a violation happened -> capture a clip -> email it" flow.

Owns the rolling VideoBuffer internally. Call process_frame() once per video
frame with that frame's detected violations; everything else (pre/post-roll
capture, per-class cooldown, writing the clip, sending the email) happens
here.
"""

import threading
import time
from datetime import datetime

from src.clip_writer import write_clip
from src.emailer import send_violation_email
from src.ppe_rules import Violation
from src.video_buffer import VideoBuffer


class AlertManager:
    def __init__(
        self,
        fps: float,
        pre_roll_seconds: float,
        post_roll_seconds: float,
        cooldown_seconds: float,
        clip_output_dir: str,
        employer_email: str,
        sender_email: str,
        sender_app_password: str,
    ):
        self.buffer = VideoBuffer(fps, pre_roll_seconds)
        self.fps = fps
        self.post_roll_frames = max(1, int(fps * post_roll_seconds))
        self.cooldown_seconds = cooldown_seconds
        self.clip_output_dir = clip_output_dir
        self.employer_email = employer_email
        self.sender_email = sender_email
        self.sender_app_password = sender_app_password

        # class_name -> unix timestamp of the last email sent for that class
        self._last_alert_time: dict[str, float] = {}
        # class_name -> in-progress post-roll capture state
        self._pending: dict[str, dict] = {}

    def process_frame(self, frame, violations: list[Violation]) -> None:
        self.buffer.add(frame)
        now = time.time()

        # Advance any captures already in progress (post-roll frames).
        for class_name in list(self._pending.keys()):
            capture = self._pending[class_name]
            capture["frames"].append(frame.copy())
            capture["frames_remaining"] -= 1
            if capture["frames_remaining"] <= 0:
                self._finalize_and_send(class_name, capture)
                del self._pending[class_name]

        # Start a new capture for any violation class that isn't already
        # being captured and isn't in its cooldown window.
        for violation in violations:
            class_name = violation.class_name
            if class_name in self._pending:
                continue
            last_alert = self._last_alert_time.get(class_name, 0.0)
            if now - last_alert < self.cooldown_seconds:
                continue

            self._last_alert_time[class_name] = now
            self._pending[class_name] = {
                "frames_remaining": self.post_roll_frames,
                "frames": [],
                "pre_roll": self.buffer.snapshot(),
            }

    def _finalize_and_send(self, class_name: str, capture: dict) -> None:
        all_frames = capture["pre_roll"] + capture["frames"]
        # Write the clip and send the email off the main thread so a slow
        # SMTP connection never causes the live video loop to stutter.
        threading.Thread(
            target=self._write_and_email,
            args=(class_name, all_frames),
            daemon=True,
        ).start()

    def _write_and_email(self, class_name: str, frames: list) -> None:
        try:
            clip_path = write_clip(
                frames, self.fps, self.clip_output_dir, class_name
            )
            subject = f"Safety Alert: {class_name} detected"
            body = (
                f"A worker was detected without required safety equipment "
                f"({class_name}) at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.\n\n"
                f"A short video clip of the incident is attached as evidence."
            )
            send_violation_email(
                subject=subject,
                body=body,
                attachment_path=clip_path,
                to_address=self.employer_email,
                from_address=self.sender_email,
                app_password=self.sender_app_password,
            )
            print(f"[alert_manager] Sent alert for '{class_name}' -> {clip_path}")
        except Exception as exc:
            print(f"[alert_manager] Failed to send alert for '{class_name}': {exc}")
