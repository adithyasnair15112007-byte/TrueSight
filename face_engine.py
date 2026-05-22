"""
TrueSight - Face Recognition Engine
DNN-based face detection (Caffe SSD) + LBPH face recognizer.
"""

import cv2
import numpy as np
import os
import shutil
from PIL import Image


class FaceEngine:
    """Handles face detection using DNN and recognition using LBPH."""

    BUNDLE_DIR = os.environ.get("BUNDLE_DIR", os.path.dirname(os.path.abspath(__file__)))
    APP_DIR = os.getcwd()

    MODELS_DIR = os.path.join(BUNDLE_DIR, "models")
    DATASET_DIR = os.path.join(APP_DIR, "dataset")
    TRAINER_PATH = os.path.join(APP_DIR, "trainer", "trained_model.yml")

    PROTOTXT = os.path.join(MODELS_DIR, "deploy.prototxt")
    CAFFEMODEL = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

    def __init__(self, detection_confidence=0.5, recognition_threshold=80):
        """
        Args:
            detection_confidence: Minimum confidence for DNN face detection (0-1).
            recognition_threshold: LBPH distance threshold. Lower = stricter matching.
        """
        self.detection_confidence = detection_confidence
        self.recognition_threshold = recognition_threshold

        # Load the DNN face detector
        if not os.path.exists(self.PROTOTXT) or not os.path.exists(self.CAFFEMODEL):
            raise FileNotFoundError(
                f"DNN model files not found in {self.MODELS_DIR}. "
                "Ensure deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel exist."
            )
        self.net = cv2.dnn.readNetFromCaffe(self.PROTOTXT, self.CAFFEMODEL)

        # Initialize LBPH recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.model_loaded = False
        if os.path.exists(self.TRAINER_PATH):
            self.recognizer.read(self.TRAINER_PATH)
            self.model_loaded = True

    def detect_faces(self, frame):
        """
        Detect faces in a frame using DNN.

        Args:
            frame: BGR numpy array.

        Returns:
            List of tuples: (startX, startY, endX, endY, confidence)
        """
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence > self.detection_confidence:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                # Clamp to frame boundaries
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w, endX)
                endY = min(h, endY)
                if endX > startX and endY > startY:
                    faces.append((startX, startY, endX, endY, confidence))

        return faces

    def recognize_face(self, face_bgr):
        """
        Recognize a face using LBPH.

        Args:
            face_bgr: BGR face crop (numpy array).

        Returns:
            (user_id, distance) if recognized, or (None, None) if unknown/no model.
        """
        if not self.model_loaded or face_bgr is None or face_bgr.size == 0:
            return None, None

        try:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (200, 200))
            user_id, distance = self.recognizer.predict(gray)

            if distance < self.recognition_threshold:
                return user_id, distance
            return None, distance
        except Exception:
            return None, None

    def collect_face_samples(self, frame, user_id):
        """
        Detect and save a face sample from the frame for training.

        Args:
            frame: BGR frame from camera.
            user_id: Integer user ID.

        Returns:
            True if a face was saved, False otherwise.
        """
        user_dir = os.path.join(self.DATASET_DIR, str(user_id))
        os.makedirs(user_dir, exist_ok=True)

        faces = self.detect_faces(frame)
        if not faces:
            return False

        # Use the largest face (closest to camera)
        faces.sort(key=lambda f: (f[2] - f[0]) * (f[3] - f[1]), reverse=True)
        startX, startY, endX, endY, _ = faces[0]

        face_crop = frame[startY:endY, startX:endX]
        if face_crop.size == 0:
            return False

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (200, 200))

        # Count existing samples
        existing = len([f for f in os.listdir(user_dir) if f.endswith(".jpg")])
        sample_path = os.path.join(user_dir, f"sample_{existing + 1}.jpg")
        cv2.imwrite(sample_path, gray)
        return True

    def get_sample_count(self, user_id):
        """Return the number of collected face samples for a user."""
        user_dir = os.path.join(self.DATASET_DIR, str(user_id))
        if not os.path.exists(user_dir):
            return 0
        return len([f for f in os.listdir(user_dir) if f.endswith(".jpg")])

    def delete_user_data(self, user_id):
        """Delete user's samples and retrain the model."""
        user_dir = os.path.join(self.DATASET_DIR, str(user_id))
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
        
        # Retrain to forget the deleted face
        num_users, num_samples = self.train()
        
        # If no users remain, clear recognizer effectively
        if num_users == 0:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.model_loaded = False
            if os.path.exists(self.TRAINER_PATH):
                os.remove(self.TRAINER_PATH)
        
        return num_users, num_samples

    def train(self):
        """
        Train the LBPH recognizer using all saved face samples in dataset/.

        Returns:
            (num_users, num_samples) trained, or (0, 0) if no data.
        """
        if not os.path.exists(self.DATASET_DIR):
            return 0, 0

        face_samples = []
        ids = []

        for user_id_str in os.listdir(self.DATASET_DIR):
            user_dir = os.path.join(self.DATASET_DIR, user_id_str)
            if not os.path.isdir(user_dir):
                continue

            try:
                user_id = int(user_id_str)
            except ValueError:
                continue

            for img_name in os.listdir(user_dir):
                if not img_name.endswith((".jpg", ".png", ".jpeg")):
                    continue
                img_path = os.path.join(user_dir, img_name)
                img = Image.open(img_path).convert("L")
                img_np = np.array(img, "uint8")
                face_samples.append(img_np)
                ids.append(user_id)

        if len(face_samples) == 0:
            return 0, 0

        # Train the recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train(face_samples, np.array(ids))

        # Save trained model
        trainer_dir = os.path.dirname(self.TRAINER_PATH)
        os.makedirs(trainer_dir, exist_ok=True)
        self.recognizer.write(self.TRAINER_PATH)
        self.model_loaded = True

        num_users = len(set(ids))
        return num_users, len(face_samples)

    def draw_detections(self, frame, faces, names=None):
        """
        Draw bounding boxes and labels on the frame.

        Args:
            frame: BGR frame (modified in-place).
            faces: List of (startX, startY, endX, endY, confidence).
            names: Optional list of (name, distance) per face.
        """
        for i, (x1, y1, x2, y2, conf) in enumerate(faces):
            # Determine color and label
            if names and i < len(names):
                name, dist = names[i]
                if name:
                    color = (0, 230, 118)  # Green — recognized
                    label = f"{name} ({dist:.0f})"
                else:
                    color = (0, 165, 255)  # Orange — unknown
                    label = f"Unknown ({dist:.0f})" if dist else "Unknown"
            else:
                color = (255, 200, 0)  # Cyan — detection only
                label = f"Face ({conf:.0%})"

            # Draw bounding box with rounded look (thick lines)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
            )

        return frame
