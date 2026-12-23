
import cv2
import pandas as pd
from ultralytics import YOLO


class OfficeDetection:

    def __init__(self):
        # Load pretrained YOLO model
        self.model = YOLO("yolov8n.pt")

    def get_center(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def is_inside(self, point, box, margin=0):
        x, y = point
        x1, y1, x2, y2 = box

        return (
            x1 - margin <= x <= x2 + margin
            and y1 - margin <= y <= y2 + margin
        )

    def detect(self, image, tracking=False):

        frame = image.copy()

        if tracking:
            results = self.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.30,
                verbose=False
            )
        else:
            results = self.model.predict(
                frame,
                conf=0.30,
                verbose=False
            )

        result = results[0]

        people = []
        phones = []
        laptops = []
        chairs = []

        # Extract detected objects
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            coordinates = box.xyxy[0].cpu().numpy().astype(int)

            if class_id == 0:
                track_id = None

                if box.id is not None:
                    track_id = int(box.id[0])

                people.append({
                    "box": coordinates,
                    "id": track_id,
                    "confidence": confidence
                })

            elif class_id == 67:
                phones.append(coordinates)

            elif class_id == 63:
                laptops.append(coordinates)

            elif class_id == 56:
                chairs.append(coordinates)

        records = []

        # Analyze each detected person
        for index, person in enumerate(people):

            x1, y1, x2, y2 = person["box"]

            person_box = (x1, y1, x2, y2)

            phone_detected = any(
                self.is_inside(
                    self.get_center(phone),
                    person_box,
                    margin=15
                )
                for phone in phones
            )

            laptop_detected = any(
                self.is_inside(
                    self.get_center(laptop),
                    person_box,
                    margin=100
                )
                for laptop in laptops
            )

            if phone_detected:
                status = "USING MOBILE"

            elif laptop_detected:
                status = "LAPTOP ACTIVITY"

            else:
                status = "PRESENT"

            employee_id = person["id"]

            if employee_id is None:
                employee_id = index + 1

            # Draw person bounding box
            color = (0, 165, 255)

            if status == "USING MOBILE":
                color = (0, 0, 255)

            elif status == "LAPTOP ACTIVITY":
                color = (0, 200, 0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = f"Employee {employee_id}: {status}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            records.append({
                "Employee ID": employee_id,
                "Status": status,
                "Confidence": round(
                    person["confidence"] * 100, 2
                )
            })

        # Draw laptop, phone and chair boxes
        for phone in phones:
            cv2.rectangle(
                frame,
                tuple(phone[:2]),
                tuple(phone[2:]),
                (255, 0, 0),
                2
            )
            cv2.putText(
                frame,
                "Mobile",
                tuple(phone[:2]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )

        for laptop in laptops:
            cv2.rectangle(
                frame,
                tuple(laptop[:2]),
                tuple(laptop[2:]),
                (0, 255, 255),
                2
            )
            cv2.putText(
                frame,
                "Laptop",
                tuple(laptop[:2]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

        for chair in chairs:
            cv2.rectangle(
                frame,
                tuple(chair[:2]),
                tuple(chair[2:]),
                (255, 255, 0),
                2
            )
            cv2.putText(
                frame,
                "Chair",
                tuple(chair[:2]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )

        return frame, pd.DataFrame(records)
