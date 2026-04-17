
import os
import cv2
import numpy as np
import threading
import time

from azure.ai.vision.face import FaceClient
from azure.core.credentials import AzureKeyCredential
from deepface import DeepFace


# Face detection Azure API
class AzureFaceDetector:
    def __init__(self):
        key = os.environ["FACE_APIKEY"]
        endpoint = os.environ["FACE_ENDPOINT"]
        self.client = FaceClient(endpoint, AzureKeyCredential(key))

    def detect_faces(self, frame):
        _, img_encoded = cv2.imencode(".jpg", frame)
        image_bytes = img_encoded.tobytes()

        faces = self.client.detect(
            image_content=image_bytes,
            detection_model="detection_03",
            recognition_model="recognition_04",
            return_face_id=False
        )
        return faces


# Emotion Analyzer
class EmotionAnalyzer:
    def analyze(self, face_crop):
        try:
            result = DeepFace.analyze(
                face_crop,
                actions=['emotion'],
                enforce_detection=False
            )
            return result[0]['dominant_emotion']
        except Exception:
            return "unknown"


# Video application
class RealTimeEmotionApp:
    def __init__(self):
        self.detector = AzureFaceDetector()
        self.emotion_model = EmotionAnalyzer()
        self.cap = cv2.VideoCapture(0)
        self.running = True

        self.raw_frame = None
        self.display_frame = None
        self.lock = threading.Lock()

        # Emotion persistence
        self.last_emotion = "Detecting..."

        # Store last detected face box
        self.last_face_box = None

        # Cooldown timer
        self.last_detection_time = 0
        self.detection_interval = 3


    def start(self):
        threading.Thread(target=self.capture_loop, daemon=True).start()
        threading.Thread(target=self.processing_loop, daemon=True).start()
        self.display_loop()


    # Capture frames continuously
    def capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            with self.lock:
                self.raw_frame = frame.copy()

                display = frame.copy()

                # Draw bounding box if we have one
                if self.last_face_box:
                    x, y, w, h = self.last_face_box
                    cv2.rectangle(display, (x, y), (x+w, y+h), (255, 0, 0), 2)

                # Draw emotion text
                cv2.putText(
                    display,
                    f"Emotion: {self.last_emotion}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                self.display_frame = display


    # Process frame with cooldown
    def processing_loop(self):
        while self.running:

            if time.time() - self.last_detection_time < self.detection_interval:
                time.sleep(0.1)
                continue

            with self.lock:
                if self.raw_frame is None:
                    continue
                frame = self.raw_frame.copy()

            self.last_detection_time = time.time()

            faces = self.detector.detect_faces(frame)

            self.last_face_box = None
            for face in faces:
                r = face.face_rectangle
                x, y, w, h = r.left, r.top, r.width, r.height

                h_frame, w_frame, _ = frame.shape

                x = max(0, x)
                y = max(0, y)
                w = min(w, w_frame - x)
                h = min(h, h_frame - y)

                face_crop = frame[y:y+h, x:x+w]

                # Save bounding box for drawing
                self.last_face_box = (x, y, w, h)

                self.last_emotion = self.emotion_model.analyze(face_crop)

                print("Detected emotion:", self.last_emotion)


    # Display frames
    def display_loop(self):
        while self.running:

            with self.lock:
                if self.display_frame is None:
                    continue
                display_frame = self.display_frame.copy()

            cv2.imshow("Azure + Local Emotion Detection", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = RealTimeEmotionApp()
    app.start()