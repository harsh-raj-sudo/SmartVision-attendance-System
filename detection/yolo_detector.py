from pathlib import Path
from ultralytics import YOLO

class PersonDetector:
    def __init__(
        self,
        model_path="models/yolo11n.pt",
        confidence_threshold=0.40,):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path)) 

    def detect(self, frame):
        """
        Detect and track multiple people.

        Returns:
            A list of dictionaries containing:
            x1, y1, x2, y2, confidence, track_id
        """

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes
            ids = boxes.id

            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                # Tracking IDs can be unavailable in some frames.
                track_id = None
                if ids is not None:
                    track_id = int(ids[index].item())

                detections.append({
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": confidence,
                    "track_id": track_id,
                })

        return detections

    def reset_tracking(self):
        """Reset tracking state before starting a new session."""
        self.model.predictor = None
