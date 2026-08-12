"""
Thin wrapper around an Ultralytics YOLO model.

Keeping this separate from main.py means the rest of the pipeline (rules,
alerting, video handling) never has to know it's YOLO specifically -- if you
swap models later, this is the only file that changes.
"""

from ultralytics import YOLO

from src.ppe_rules import Detection


class PPEDetector:
    def __init__(self, weights_path: str, confidence_threshold: float = 0.5):
        self.model = YOLO(weights_path)
        self.confidence_threshold = confidence_threshold
        # Ultralytics stores class-index -> class-name as a dict on the model.
        self.class_names: dict[int, str] = self.model.names

    def detect(self, frame) -> list[Detection]:
        """
        Run one inference pass on a single BGR frame (as returned by
        cv2.VideoCapture.read()) and return a list of Detection objects
        above the configured confidence threshold.
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                detections.append(
                    Detection(
                        class_name=self.class_names.get(class_id, str(class_id)),
                        confidence=confidence,
                        box=(x1, y1, x2, y2),
                    )
                )
        return detections
