"""
TrueSight - Camera Manager
QThread-based video capture for non-blocking GUI updates.
Supports both local webcam indices and RTSP/IP camera URLs.
"""

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, QMutex
from PyQt5.QtGui import QImage


class CameraManager(QThread):
    """
    Threaded video capture that emits frames as QImage signals.
    Keeps the GUI responsive while continuously reading from the camera.
    Supports integer indices (local webcams) or string URLs (RTSP/IP cameras).
    """

    frame_ready = pyqtSignal(np.ndarray)  # Raw BGR frame for processing
    error_occurred = pyqtSignal(str)       # Error message signal

    def __init__(self, camera_source=0, width=1280, height=720, parent=None):
        super().__init__(parent)
        self.camera_source = camera_source  # int index or str URL
        self.width = width
        self.height = height
        self._running = False
        self._mutex = QMutex()
        self.cap = None

    @property
    def is_running(self):
        return self._running

    def set_source(self, source):
        """Set camera source (integer index or URL string)."""
        self.camera_source = source

    def run(self):
        """Main capture loop — runs in a separate thread."""
        self.cap = cv2.VideoCapture(self.camera_source)

        if not self.cap.isOpened():
            source_str = str(self.camera_source)
            self.error_occurred.emit(
                f"Could not open camera source: {source_str}\n"
                "Check the connection, URL, or camera index."
            )
            return

        # Set resolution (only effective for local cameras, ignored for RTSP)
        if isinstance(self.camera_source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self._running = True

        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                self.error_occurred.emit("Failed to read frame from camera.")
                break

            self.frame_ready.emit(frame)

            # ~30 FPS
            self.msleep(33)

        # Cleanup
        if self.cap:
            self.cap.release()
            self.cap = None

    def stop(self):
        """Signal the capture loop to stop."""
        self._running = False
        self.wait(3000)  # Wait up to 3 seconds for thread to finish

    def release(self):
        """Release camera resources."""
        self.stop()
        if self.cap:
            self.cap.release()
            self.cap = None

    @staticmethod
    def frame_to_qimage(frame):
        """Convert an OpenCV BGR frame to QImage for display in QLabel."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        return QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)

    @staticmethod
    def detect_available_cameras(max_index=5):
        """Probe for available local camera indices."""
        available = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        return available
