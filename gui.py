"""
TrueSight - GUI Dashboard
Modern dark-themed PyQt5 interface for CCTV attendance monitoring.
"""

import os
import sys
from datetime import datetime

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSlot, QSize, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon, QColor, QPainter, QPen, QLinearGradient
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QFrame, QDialog, QLineEdit, QProgressBar, QMessageBox, QFileDialog,
    QGraphicsDropShadowEffect, QSplitter, QSpacerItem, QSizePolicy,
    QApplication, QComboBox, QRadioButton, QButtonGroup, QStackedWidget,
    QToolButton
)

from camera_manager import CameraManager
from face_engine import FaceEngine
from database_manager import DatabaseManager


# ═══════════════════════════════════════════════════════════════
#  STYLESHEET
# ═══════════════════════════════════════════════════════════════

STYLESHEET = """
/* ── Global ───────────────────────────────────────────────── */
QMainWindow, QWidget {
    background-color: #0a0e1a;
    color: #e0e6ed;
    font-family: 'Segoe UI', 'Roboto', sans-serif;
    font-size: 13px;
}

/* ── Panels / Cards ───────────────────────────────────────── */
QFrame#card {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QFrame#cameraCard {
    background-color: #0d1117;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QFrame#statusCard {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 8px;
}
QFrame#recognitionCard {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #0f172a, stop:1 #1a1f3a);
    border: 1px solid #2d3a5c;
    border-radius: 12px;
}

/* ── Buttons ──────────────────────────────────────────────── */
QPushButton {
    background-color: #1e293b;
    color: #e0e6ed;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
    font-size: 12px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #00d4ff;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton#startBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #059669, stop:1 #10b981);
    border: none;
    color: white;
}
QPushButton#startBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #047857, stop:1 #059669);
}
QPushButton#stopBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #dc2626, stop:1 #ef4444);
    border: none;
    color: white;
}
QPushButton#stopBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #b91c1c, stop:1 #dc2626);
}
QPushButton#registerBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #7c3aed, stop:1 #8b5cf6);
    border: none;
    color: white;
}
QPushButton#registerBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #6d28d9, stop:1 #7c3aed);
}
QPushButton#attendanceBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284c7, stop:1 #0ea5e9);
    border: none;
    color: white;
}
QPushButton#attendanceBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0369a1, stop:1 #0284c7);
}
QPushButton#exportBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #d97706, stop:1 #f59e0b);
    border: none;
    color: white;
}
QPushButton#exportBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #b45309, stop:1 #d97706);
}
QPushButton#addCamBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0d9488, stop:1 #14b8a6);
    border: none;
    color: white;
}
QPushButton#addCamBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0f766e, stop:1 #0d9488);
}
QPushButton:disabled {
    background-color: #1e293b;
    color: #475569;
    border: 1px solid #1e293b;
}
QRadioButton {
    color: #e0e6ed;
    font-size: 13px;
    spacing: 8px;
}
QRadioButton::indicator {
    width: 16px;
    height: 16px;
    border-radius: 8px;
    border: 2px solid #475569;
    background: #0f172a;
}
QRadioButton::indicator:checked {
    background: #00d4ff;
    border-color: #00d4ff;
}

/* ── Table ────────────────────────────────────────────────── */
QTableWidget {
    background-color: #0f172a;
    alternate-background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 8px;
    gridline-color: #1e293b;
    selection-background-color: #1e3a5f;
    font-size: 12px;
}
QTableWidget::item {
    padding: 6px 10px;
    border-bottom: 1px solid #1e293b;
}
QHeaderView::section {
    background-color: #111827;
    color: #94a3b8;
    border: none;
    border-bottom: 2px solid #00d4ff;
    padding: 8px 10px;
    font-weight: 700;
    font-size: 11px;
    text-transform: uppercase;
}
QTableWidget QScrollBar:vertical {
    background-color: #0f172a;
    width: 8px;
    border-radius: 4px;
}
QTableWidget QScrollBar::handle:vertical {
    background-color: #334155;
    border-radius: 4px;
    min-height: 30px;
}

/* ── Dialog / Input ───────────────────────────────────────── */
QDialog {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
}
QLineEdit {
    background-color: #0f172a;
    color: #e0e6ed;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 14px;
}
QLineEdit:focus {
    border-color: #00d4ff;
}
QProgressBar {
    background-color: #1e293b;
    border: none;
    border-radius: 6px;
    height: 12px;
    text-align: center;
    color: white;
    font-size: 10px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #7c3aed, stop:1 #00d4ff);
    border-radius: 6px;
}

/* ── Labels ───────────────────────────────────────────────── */
QLabel#title {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#subtitle {
    color: #64748b;
    font-size: 11px;
    font-weight: 400;
}
QLabel#sectionTitle {
    color: #94a3b8;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 2px;
}
QLabel#statValue {
    color: #f8fafc;
    font-size: 26px;
    font-weight: 800;
}
QLabel#statLabel {
    color: #64748b;
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
}
QLabel#recognizedName {
    color: #00d4ff;
    font-size: 20px;
    font-weight: 700;
}
QLabel#cameraPlaceholder {
    color: #334155;
    font-size: 16px;
    font-weight: 600;
}
QComboBox {
    background-color: #1e293b;
    color: #e0e6ed;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
    font-size: 12px;
    min-width: 160px;
}
QComboBox:hover {
    border-color: #00d4ff;
}
QComboBox::drop-down {
    border: none;
    padding-right: 8px;
}
QComboBox::down-arrow {
    image: none;
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #1e293b;
    color: #e0e6ed;
    border: 1px solid #334155;
    selection-background-color: #334155;
    selection-color: #00d4ff;
    padding: 4px;
}
QLabel#logLabel {
    color: #94a3b8;
    font-size: 11px;
}
"""


# ═══════════════════════════════════════════════════════════════
#  STATUS INDICATOR WIDGET
# ═══════════════════════════════════════════════════════════════

class StatusDot(QWidget):
    """Animated colored dot indicator."""

    def __init__(self, label_text, color="#475569", parent=None):
        super().__init__(parent)
        self._color = QColor(color)
        self.setFixedSize(140, 40)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(8)

        self._dot = QWidget()
        self._dot.setFixedSize(10, 10)
        self._dot.setStyleSheet(f"""
            background-color: {color};
            border-radius: 5px;
        """)

        self._label = QLabel(label_text)
        self._label.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")

        layout.addWidget(self._dot)
        layout.addWidget(self._label)
        layout.addStretch()

    def set_active(self, active, color=None):
        c = color or ("#10b981" if active else "#475569")
        self._color = QColor(c)
        self._dot.setStyleSheet(f"""
            background-color: {c};
            border-radius: 5px;
        """)


# ═══════════════════════════════════════════════════════════════
#  STAT CARD WIDGET
# ═══════════════════════════════════════════════════════════════

class StatCard(QFrame):
    """Compact stat display card."""

    def __init__(self, label, value="0", accent="#00d4ff", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFixedHeight(90)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(2)

        # Accent bar
        accent_bar = QFrame()
        accent_bar.setFixedHeight(3)
        accent_bar.setStyleSheet(f"background-color: {accent}; border-radius: 1px;")

        self._value_label = QLabel(value)
        self._value_label.setObjectName("statValue")

        self._text_label = QLabel(label)
        self._text_label.setObjectName("statLabel")

        layout.addWidget(accent_bar)
        layout.addWidget(self._value_label)
        layout.addWidget(self._text_label)

        # Subtle glow
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(accent))
        shadow.setOffset(0, 0)
        self.setGraphicsEffect(shadow)

    def set_value(self, value):
        self._value_label.setText(str(value))


# ═══════════════════════════════════════════════════════════════
#  MANAGE USERS DIALOG
# ═══════════════════════════════════════════════════════════════

class ManageUsersDialog(QDialog):
    """Dialog for listing and deleting registered users."""

    def __init__(self, face_engine, db_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manage Users")
        self.setFixedSize(600, 400)
        self.setStyleSheet(STYLESHEET)

        self.engine = face_engine
        self.db = db_manager

        self._build_ui()
        self._load_users()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("🛠  Manage Users")
        title.setStyleSheet("color: #f8fafc; font-size: 18px; font-weight: 700;")
        layout.addWidget(title)
        
        desc = QLabel("View or remove registered users. Deleting a user will completely remove their face dataset images, retrain the AI, and delete their attendance logs.")
        desc.setStyleSheet("color: #94a3b8; font-size: 12px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["ID", "Name", "Registered", "Action"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

    def _load_users(self):
        self.table.setRowCount(0)
        users = self.db.get_all_users()
        self.table.setRowCount(len(users))
        for row, user in enumerate(users):
            id_item = QTableWidgetItem(str(user["id"]))
            id_item.setForeground(QColor("#e0e6ed"))
            name_item = QTableWidgetItem(user["name"])
            name_item.setForeground(QColor("#00d4ff"))
            date_item = QTableWidgetItem(str(user["created_at"])[:10])
            date_item.setForeground(QColor("#94a3b8"))
            
            self.table.setItem(row, 0, id_item)
            self.table.setItem(row, 1, name_item)
            self.table.setItem(row, 2, date_item)

            del_btn = QPushButton("Delete")
            del_btn.setStyleSheet("background: #ef4444; color: white; border: none; padding: 4px 8px;")
            del_btn.clicked.connect(lambda _, uid=user["id"], name=user["name"]: self._delete_user(uid, name))
            self.table.setCellWidget(row, 3, del_btn)

    def _delete_user(self, user_id, user_name):
        reply = QMessageBox.question(
            self, 'Confirm Deletion',
            f"Are you sure you want to completely delete user '{user_name}'?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.db.delete_user(user_id)
            self.engine.delete_user_data(user_id)
            self._load_users()

# ═══════════════════════════════════════════════════════════════
#  ADD CAMERA DIALOG
# ═══════════════════════════════════════════════════════════════

class AddCameraDialog(QDialog):
    """Dialog for adding a new camera source (local or RTSP/IP)."""

    def __init__(self, existing_sources=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Camera")
        self.setFixedSize(460, 320)
        self.setStyleSheet(STYLESHEET)
        self.result_source = None
        self.result_label = None
        self._existing = existing_sources or []
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("📷  Add Camera Source")
        title.setStyleSheet("color: #f8fafc; font-size: 18px; font-weight: 700;")
        layout.addWidget(title)

        desc = QLabel("Add a local USB webcam or a network IP/RTSP camera stream.")
        desc.setStyleSheet("color: #94a3b8; font-size: 12px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # Camera type selector
        type_layout = QHBoxLayout()
        self.radio_local = QRadioButton("Local Webcam")
        self.radio_network = QRadioButton("Network / RTSP")
        self.radio_local.setChecked(True)

        type_group = QButtonGroup(self)
        type_group.addButton(self.radio_local)
        type_group.addButton(self.radio_network)

        type_layout.addWidget(self.radio_local)
        type_layout.addWidget(self.radio_network)
        type_layout.addStretch()
        layout.addLayout(type_layout)

        # Stacked inputs
        self._stack = QStackedWidget()

        # Page 0: Local camera index
        local_page = QWidget()
        local_lay = QVBoxLayout(local_page)
        local_lay.setContentsMargins(0, 0, 0, 0)
        lbl1 = QLabel("Camera Index (e.g. 0, 1, 2):")
        lbl1.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.index_input = QLineEdit()
        self.index_input.setPlaceholderText("0")
        local_lay.addWidget(lbl1)
        local_lay.addWidget(self.index_input)
        local_lay.addStretch()
        self._stack.addWidget(local_page)

        # Page 1: Network URL
        net_page = QWidget()
        net_lay = QVBoxLayout(net_page)
        net_lay.setContentsMargins(0, 0, 0, 0)
        lbl2 = QLabel("RTSP / HTTP URL:")
        lbl2.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("rtsp://user:pass@192.168.1.100:554/stream")
        net_lay.addWidget(lbl2)
        net_lay.addWidget(self.url_input)
        net_lay.addStretch()
        self._stack.addWidget(net_page)

        layout.addWidget(self._stack)

        # Label
        lbl3 = QLabel("Display Name (optional):")
        lbl3.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.label_input = QLineEdit()
        self.label_input.setPlaceholderText("e.g. Front Door, Lobby Cam")
        layout.addWidget(lbl3)
        layout.addWidget(self.label_input)

        # Toggle stacked pages
        self.radio_local.toggled.connect(lambda checked: self._stack.setCurrentIndex(0 if checked else 1))

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        add_btn = QPushButton("✚  Add Camera")
        add_btn.setObjectName("addCamBtn")
        add_btn.clicked.connect(self._on_add)
        btn_layout.addWidget(cancel_btn)
        btn_layout.addWidget(add_btn)
        layout.addLayout(btn_layout)

    def _on_add(self):
        if self.radio_local.isChecked():
            text = self.index_input.text().strip()
            if not text:
                text = "0"
            try:
                source = int(text)
            except ValueError:
                QMessageBox.warning(self, "Invalid Input", "Camera index must be a number (e.g. 0, 1, 2).")
                return
            default_label = f"Camera {source}"
        else:
            source = self.url_input.text().strip()
            if not source:
                QMessageBox.warning(self, "Input Required", "Please enter an RTSP or HTTP camera URL.")
                return
            default_label = source.split("@")[-1].split("/")[0] if "@" in source else "IP Camera"

        # Check for duplicates
        for existing_source, _ in self._existing:
            if existing_source == source:
                QMessageBox.warning(self, "Duplicate", "This camera source is already added.")
                return

        self.result_source = source
        self.result_label = self.label_input.text().strip() or default_label
        self.accept()


# ═══════════════════════════════════════════════════════════════
#  FACE REGISTRATION DIALOG
# ═══════════════════════════════════════════════════════════════

class RegisterDialog(QDialog):
    """Dialog for registering a new face with the camera."""

    REQUIRED_SAMPLES = 30

    def __init__(self, camera_manager, face_engine, db_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Register New Face")
        self.setFixedSize(500, 520)
        self.setStyleSheet(STYLESHEET)

        self.camera = camera_manager
        self.engine = face_engine
        self.db = db_manager
        self.user_id = None
        self.sample_count = 0


        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        # Title
        title = QLabel("👤  Register New Face")
        title.setStyleSheet("color: #f8fafc; font-size: 18px; font-weight: 700;")
        layout.addWidget(title)

        desc = QLabel("Enter the person's name and look at the camera.\nThe system will capture 30 face samples automatically.")
        desc.setStyleSheet("color: #94a3b8; font-size: 12px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # Name input
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter full name...")
        layout.addWidget(self.name_input)

        # Camera preview
        self.preview_label = QLabel()
        self.preview_label.setFixedSize(452, 260)
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet(
            "background-color: #0a0e1a; border: 1px solid #1e293b; border-radius: 8px;"
        )
        self.preview_label.setText("Camera preview will appear here")
        self.preview_label.setStyleSheet(
            "background-color: #0a0e1a; border: 1px solid #1e293b; border-radius: 8px;"
            "color: #334155; font-size: 13px;"
        )
        layout.addWidget(self.preview_label)

        # Progress
        self.progress = QProgressBar()
        self.progress.setMaximum(self.REQUIRED_SAMPLES)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status_label = QLabel("Ready to capture")
        self.status_label.setStyleSheet("color: #64748b; font-size: 11px;")
        layout.addWidget(self.status_label)

        # Buttons
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start Capture")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self._start_capture)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)



    @pyqtSlot(np.ndarray)
    def _on_frame(self, frame):
        """Update preview from camera."""
        display = frame.copy()
        faces = self.engine.detect_faces(display)
        self.engine.draw_detections(display, faces)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        scaled = QPixmap.fromImage(qimg).scaled(
            self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.preview_label.setPixmap(scaled)



    @pyqtSlot(np.ndarray)
    def _try_collect(self, frame):
        if self.sample_count >= self.REQUIRED_SAMPLES:
            return
        if self.engine.collect_face_samples(frame, self.user_id):
            self.sample_count += 1
            self.progress.setValue(self.sample_count)
            self.status_label.setText(
                f"📸 Captured {self.sample_count}/{self.REQUIRED_SAMPLES} samples"
            )
            if self.sample_count >= self.REQUIRED_SAMPLES:
                self._finish_capture()

    def _finish_capture(self):
        try:
            self.camera.frame_ready.disconnect(self._try_collect)
        except TypeError:
            pass

        self.status_label.setText("🧠 Training model...")
        self.status_label.setStyleSheet("color: #f59e0b; font-size: 11px;")
        QApplication.processEvents()

        num_users, num_samples = self.engine.train()

        self.status_label.setText(
            f"✅ Done! Trained {num_users} user(s) with {num_samples} samples."
        )
        self.status_label.setStyleSheet("color: #10b981; font-size: 11px;")
        self.start_btn.setText("✓  Complete")
        self.start_btn.setEnabled(True)
        try:
            self.start_btn.clicked.disconnect(self._start_capture)
        except TypeError:
            pass
        self.start_btn.clicked.connect(self.accept)

    def _start_capture(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Input Required", "Please enter a name.")
            return

        if not self.camera.is_running:
            QMessageBox.warning(self, "Camera Required", "Start the camera first before registering.")
            return

        self.user_id = self.db.add_user(name)
        self.sample_count = 0
        self.progress.setValue(0)
        self.name_input.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.status_label.setText("📸 Capturing... Look at the camera!")
        self.status_label.setStyleSheet("color: #00d4ff; font-size: 11px;")

        # Connect ONLY try_collect (on_frame is already connected dynamically when dialog opens)
        self.camera.frame_ready.connect(self._try_collect)

    def reject(self):
        # Clean up camera signals to prevent crash or duplicate calls on closed widget
        try:
            self.camera.frame_ready.disconnect(self._on_frame)
        except TypeError:
            pass
        try:
            self.camera.frame_ready.disconnect(self._try_collect)
        except TypeError:
            pass
        super().reject()


# ═══════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════

class TrueSightDashboard(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrueSight — AI Attendance System")
        self.setMinimumSize(1200, 750)
        self.setStyleSheet(STYLESHEET)

        # Core systems
        self.db = DatabaseManager()
        self.engine = FaceEngine()

        # Dynamic camera sources mapping index -> (source_id/url, name)
        # Probe local cameras on start
        available = CameraManager.detect_available_cameras()
        if available:
            self._camera_sources = [(i, f"Camera {i}") for i in available]
        else:
            self._camera_sources = [(0, "Camera 0")]

        self.camera = CameraManager(camera_source=self._camera_sources[0][0])
        self.camera.frame_ready.connect(self._on_frame)
        self.camera.error_occurred.connect(self._on_camera_error)

        # State
        self._attendance_active = False
        self._last_recognized = ("—", "—")
        self._frame_counter = 0

        self._build_ui()
        self._refresh_stats()
        self._refresh_attendance_table()

        # Periodic UI refresh
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._refresh_stats)
        self._refresh_timer.start(5000)

    # ── UI Construction ───────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)

        # ── Top Bar ───────────────────────────────────────────
        top_bar = QHBoxLayout()
        top_bar.setSpacing(12)

        # Logo / Title
        title_col = QVBoxLayout()
        title_col.setSpacing(0)

        title = QLabel()
        bundle_dir = os.environ.get("BUNDLE_DIR", "")
        logo_path = os.path.join(bundle_dir, "logo.png") if bundle_dir else "logo.png"
        logo_pixmap = QPixmap(logo_path)
        if not logo_pixmap.isNull():
            title.setPixmap(logo_pixmap.scaledToHeight(45, Qt.SmoothTransformation))
        else:
            title.setText("◉  TRUESIGHT")
            title.setObjectName("title")

        subtitle = QLabel("AI-Powered CCTV Attendance System  •  Real-time Face Recognition")
        subtitle.setObjectName("subtitle")

        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        top_bar.addLayout(title_col)
        top_bar.addStretch()

        # Status dots
        self.status_camera = StatusDot("Camera")
        self.status_recognition = StatusDot("Recognition")
        self.status_db = StatusDot("Database")
        self.status_db.set_active(True)

        top_bar.addWidget(self.status_camera)
        top_bar.addWidget(self.status_recognition)
        top_bar.addWidget(self.status_db)

        root.addLayout(top_bar)

        # ── Stat Cards Row ────────────────────────────────────
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)

        self.stat_registered = StatCard("Registered Users", "0", "#8b5cf6")
        self.stat_today = StatCard("Today's Attendance", "0", "#00d4ff")
        self.stat_detected = StatCard("Faces Detected", "0", "#10b981")
        self.stat_fps = StatCard("Status", "IDLE", "#f59e0b")

        stats_row.addWidget(self.stat_registered)
        stats_row.addWidget(self.stat_today)
        stats_row.addWidget(self.stat_detected)
        stats_row.addWidget(self.stat_fps)

        root.addLayout(stats_row)

        # ── Main Content (Camera + Sidebar) ───────────────────
        content = QHBoxLayout()
        content.setSpacing(12)

        # Left - Camera Feed
        camera_frame = QFrame()
        camera_frame.setObjectName("cameraCard")
        camera_layout = QVBoxLayout(camera_frame)
        camera_layout.setContentsMargins(12, 12, 12, 12)
        camera_layout.setSpacing(8)

        cam_header = QHBoxLayout()
        cam_title = QLabel("🎥  LIVE CAMERA FEED")
        cam_title.setObjectName("sectionTitle")
        self.cam_time = QLabel("")
        self.cam_time.setStyleSheet("color: #475569; font-size: 11px;")
        cam_header.addWidget(cam_title)
        cam_header.addStretch()
        cam_header.addWidget(self.cam_time)
        camera_layout.addLayout(cam_header)

        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 400)
        self.camera_label.setStyleSheet(
            "background-color: #080b14; border-radius: 8px;"
        )
        self._set_camera_placeholder()
        camera_layout.addWidget(self.camera_label, 1)

        content.addWidget(camera_frame, 3)

        # Right - Sidebar
        sidebar = QVBoxLayout()
        sidebar.setSpacing(12)

        # Recognition status
        rec_frame = QFrame()
        rec_frame.setObjectName("recognitionCard")
        rec_layout = QVBoxLayout(rec_frame)
        rec_layout.setContentsMargins(16, 16, 16, 16)
        rec_layout.setSpacing(6)

        rec_title = QLabel("🔍  LAST RECOGNIZED")
        rec_title.setObjectName("sectionTitle")
        rec_layout.addWidget(rec_title)

        self.recognized_name = QLabel("—")
        self.recognized_name.setObjectName("recognizedName")
        rec_layout.addWidget(self.recognized_name)

        self.recognized_conf = QLabel("Confidence: —")
        self.recognized_conf.setStyleSheet("color: #64748b; font-size: 12px;")
        rec_layout.addWidget(self.recognized_conf)

        self.recognized_time = QLabel("")
        self.recognized_time.setStyleSheet("color: #475569; font-size: 11px;")
        rec_layout.addWidget(self.recognized_time)

        sidebar.addWidget(rec_frame)

        # Attendance Log Table
        log_frame = QFrame()
        log_frame.setObjectName("card")
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(12, 12, 12, 12)
        log_layout.setSpacing(8)

        log_header = QHBoxLayout()
        log_title = QLabel("📋  ATTENDANCE LOG")
        log_title.setObjectName("sectionTitle")
        self.log_count = QLabel("0 records")
        self.log_count.setObjectName("logLabel")
        log_header.addWidget(log_title)
        log_header.addStretch()
        log_header.addWidget(self.log_count)
        log_layout.addLayout(log_header)

        self.attendance_table = QTableWidget()
        self.attendance_table.setColumnCount(3)
        self.attendance_table.setHorizontalHeaderLabels(["Name", "Date", "Time"])
        self.attendance_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.attendance_table.verticalHeader().setVisible(False)
        self.attendance_table.setAlternatingRowColors(True)
        self.attendance_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.attendance_table.setEditTriggers(QTableWidget.NoEditTriggers)
        log_layout.addWidget(self.attendance_table, 1)

        sidebar.addWidget(log_frame, 1)

        content.addLayout(sidebar, 2)
        root.addLayout(content, 1)

        # ── Bottom Toolbar ────────────────────────────────────
        toolbar = QFrame()
        toolbar.setObjectName("card")
        toolbar.setFixedHeight(60)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(16, 8, 16, 8)
        tb_layout.setSpacing(10)

        self.camera_selector = QComboBox()
        for _, label in self._camera_sources:
            self.camera_selector.addItem(label)
        self.camera_selector.currentIndexChanged.connect(self._change_camera)

        self.btn_add_cam = QPushButton("✚  Add Camera")
        self.btn_add_cam.setObjectName("addCamBtn")
        self.btn_add_cam.clicked.connect(self._open_add_camera_dialog)

        self.btn_start_cam = QPushButton("▶  Start Camera")
        self.btn_start_cam.setObjectName("startBtn")
        self.btn_start_cam.clicked.connect(self._start_camera)

        self.btn_stop_cam = QPushButton("⏹  Stop Camera")
        self.btn_stop_cam.setObjectName("stopBtn")
        self.btn_stop_cam.setEnabled(False)
        self.btn_stop_cam.clicked.connect(self._stop_camera)

        self.btn_register = QPushButton("👤  Register Face")
        self.btn_register.setObjectName("registerBtn")
        self.btn_register.clicked.connect(self._open_register_dialog)
        
        self.btn_manage = QPushButton("🛠  Manage Users")
        self.btn_manage.clicked.connect(self._open_manage_dialog)
        self.btn_manage.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #475569, stop:1 #64748b);
                border: none; color: white;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #334155, stop:1 #475569);
            }
        """)

        self.btn_attendance = QPushButton("📋  Start Attendance")
        self.btn_attendance.setObjectName("attendanceBtn")
        self.btn_attendance.clicked.connect(self._toggle_attendance)

        self.btn_export = QPushButton("📥  Export CSV")
        self.btn_export.setObjectName("exportBtn")
        self.btn_export.clicked.connect(self._export_csv)

        tb_layout.addWidget(self.camera_selector)
        tb_layout.addWidget(self.btn_add_cam)
        tb_layout.addWidget(self.btn_start_cam)
        tb_layout.addWidget(self.btn_stop_cam)
        tb_layout.addWidget(self.btn_register)
        tb_layout.addWidget(self.btn_manage)
        tb_layout.addWidget(self.btn_attendance)
        tb_layout.addStretch()
        tb_layout.addWidget(self.btn_export)

        root.addWidget(toolbar)

    def _set_camera_placeholder(self):
        """Show placeholder text when camera is off."""
        self.camera_label.setText(
            "◉  CAMERA OFFLINE\n\n"
            "Click \"Start Camera\" to begin\n"
            "video feed and face detection"
        )
        self.camera_label.setStyleSheet(
            "background-color: #080b14; border-radius: 8px;"
            "color: #1e293b; font-size: 15px; font-weight: 600;"
        )

    # ── Camera Controls ───────────────────────────────────────

    def _start_camera(self):
        if not self.camera.is_running:
            self.camera.start()
            self.btn_start_cam.setEnabled(False)
            self.btn_stop_cam.setEnabled(True)
            self.status_camera.set_active(True)
            self.stat_fps.set_value("LIVE")
            self.camera_label.setStyleSheet(
                "background-color: #080b14; border-radius: 8px;"
            )

    def _stop_camera(self):
        if self.camera.is_running:
            self.camera.stop()
            self.btn_start_cam.setEnabled(True)
            self.btn_stop_cam.setEnabled(False)
            self.status_camera.set_active(False)
            self.stat_fps.set_value("IDLE")
            self._set_camera_placeholder()

            if self._attendance_active:
                self._toggle_attendance()

    def _on_camera_error(self, msg):
        QMessageBox.critical(self, "Camera Error", msg)
        self.btn_start_cam.setEnabled(True)
        self.btn_stop_cam.setEnabled(False)
        self.status_camera.set_active(False, "#ef4444")

    # ── Frame Processing ──────────────────────────────────────

    @pyqtSlot(np.ndarray)
    def _on_frame(self, frame):
        """Process each frame: detect, recognize, draw, display."""
        self._frame_counter += 1
        display = frame.copy()

        # Update timestamp
        now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        self.cam_time.setText(now)

        # Face detection
        faces = self.engine.detect_faces(display)
        self.stat_detected.set_value(str(len(faces)))

        names = []
        for (x1, y1, x2, y2, conf) in faces:
            face_crop = frame[y1:y2, x1:x2]
            user_id, distance = self.engine.recognize_face(face_crop)

            if user_id is not None:
                user_name = self.db.get_user_by_id(user_id)
                if user_name:
                    names.append((user_name, distance))

                    # Update recognition panel
                    self.recognized_name.setText(user_name)
                    self.recognized_conf.setText(f"Confidence: {distance:.1f} (distance)")
                    self.recognized_time.setText(f"Detected at {now}")

                    # Log attendance if active
                    if self._attendance_active:
                        logged = self.db.log_attendance(user_id, user_name, distance)
                        if logged:
                            self._refresh_attendance_table()
                else:
                    names.append((None, distance))
            else:
                names.append((None, distance))

        # Draw detections on display frame
        self.engine.draw_detections(display, faces, names)

        # Draw CCTV-style overlay
        self._draw_overlay(display)

        # Convert to QPixmap and display
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        scaled = QPixmap.fromImage(qimg).scaled(
            self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.camera_label.setPixmap(scaled)

    def _draw_overlay(self, frame):
        """Draw CCTV-style HUD overlay on the frame."""
        h, w = frame.shape[:2]
        now = datetime.now()

        # Top-left: TrueSight branding
        cv2.putText(frame, "TRUESIGHT", (15, 30),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 212, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, now.strftime("%Y-%m-%d %H:%M:%S"), (15, 55),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 130, 160), 1, cv2.LINE_AA)

        # Corner brackets (CCTV style)
        bracket_len = 30
        bracket_color = (0, 212, 255)
        thickness = 2

        # Top-left corner
        cv2.line(frame, (5, 5), (5 + bracket_len, 5), bracket_color, thickness)
        cv2.line(frame, (5, 5), (5, 5 + bracket_len), bracket_color, thickness)
        # Top-right corner
        cv2.line(frame, (w - 5, 5), (w - 5 - bracket_len, 5), bracket_color, thickness)
        cv2.line(frame, (w - 5, 5), (w - 5, 5 + bracket_len), bracket_color, thickness)
        # Bottom-left corner
        cv2.line(frame, (5, h - 5), (5 + bracket_len, h - 5), bracket_color, thickness)
        cv2.line(frame, (5, h - 5), (5, h - 5 - bracket_len), bracket_color, thickness)
        # Bottom-right corner
        cv2.line(frame, (w - 5, h - 5), (w - 5 - bracket_len, h - 5), bracket_color, thickness)
        cv2.line(frame, (w - 5, h - 5), (w - 5, h - 5 - bracket_len), bracket_color, thickness)

        # Recording indicator
        if self._attendance_active:
            cv2.circle(frame, (w - 25, 30), 8, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (w - 60, 35),
                         cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    # ── Attendance Controls ───────────────────────────────────

    def _toggle_attendance(self):
        self._attendance_active = not self._attendance_active
        if self._attendance_active:
            self.btn_attendance.setText("⏹  Stop Attendance")
            self.btn_attendance.setStyleSheet(
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                "stop:0 #dc2626, stop:1 #ef4444); border:none; color:white;"
                "border-radius:8px; padding:10px 20px; font-weight:600; font-size:12px; min-height:20px;"
            )
            self.status_recognition.set_active(True, "#00d4ff")
        else:
            self.btn_attendance.setText("📋  Start Attendance")
            self.btn_attendance.setObjectName("attendanceBtn")
            self.btn_attendance.setStyleSheet(
                "background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                "stop:0 #0284c7, stop:1 #0ea5e9); border:none; color:white;"
                "border-radius:8px; padding:10px 20px; font-weight:600; font-size:12px; min-height:20px;"
            )
            self.status_recognition.set_active(False)

    # ── Camera Switching ──────────────────────────────────────
    
    def _change_camera(self, index):
        if index < 0 or index >= len(self._camera_sources):
            return
        was_running = self.camera.is_running
        if was_running:
            self._stop_camera()
        source = self._camera_sources[index][0]
        self.camera.set_source(source)
        if was_running:
            self._start_camera()

    # ── Registration & User Management ────────────────────────

    def _open_add_camera_dialog(self):
        dialog = AddCameraDialog(existing_sources=self._camera_sources, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            source = dialog.result_source
            label = dialog.result_label
            self._camera_sources.append((source, label))
            self.camera_selector.addItem(label)
            # Select the newly added camera
            self.camera_selector.setCurrentIndex(len(self._camera_sources) - 1)

    def _open_register_dialog(self):
        # Temporarily disconnect main window preview to avoid double detection overhead
        try:
            self.camera.frame_ready.disconnect(self._on_frame)
        except TypeError:
            pass

        dialog = RegisterDialog(self.camera, self.engine, self.db, self)
        
        # Show live preview in the dialog immediately if camera is running
        if self.camera.is_running:
            self.camera.frame_ready.connect(dialog._on_frame)

        dialog.exec_()

        # Disconnect dialog preview if still connected
        try:
            self.camera.frame_ready.disconnect(dialog._on_frame)
        except TypeError:
            pass

        # Reconnect main window preview
        self.camera.frame_ready.connect(self._on_frame)
        self._refresh_stats()

    def _open_manage_dialog(self):
        dialog = ManageUsersDialog(self.engine, self.db, self)
        dialog.exec_()
        self._refresh_stats()

    # ── Export ────────────────────────────────────────────────

    def _export_csv(self):
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Export Attendance", "attendance_export.csv",
            "CSV Files (*.csv)"
        )
        if filepath:
            path, count = self.db.export_to_csv(filepath)
            QMessageBox.information(
                self, "Export Complete",
                f"Exported {count} attendance records to:\n{path}"
            )

    # ── Data Refresh ──────────────────────────────────────────

    def _refresh_stats(self):
        self.stat_registered.set_value(str(self.db.get_user_count()))
        self.stat_today.set_value(str(self.db.get_today_attendance_count()))

    def _refresh_attendance_table(self):
        logs = self.db.get_attendance_logs(limit=50)
        self.attendance_table.setRowCount(len(logs))
        self.log_count.setText(f"{len(logs)} records")

        for row, log in enumerate(logs):
            ts = datetime.strptime(log["timestamp"], "%Y-%m-%d %H:%M:%S")

            name_item = QTableWidgetItem(log["name"])
            name_item.setForeground(QColor("#e0e6ed"))

            date_item = QTableWidgetItem(ts.strftime("%Y-%m-%d"))
            date_item.setForeground(QColor("#94a3b8"))

            time_item = QTableWidgetItem(ts.strftime("%H:%M:%S"))
            time_item.setForeground(QColor("#00d4ff"))

            self.attendance_table.setItem(row, 0, name_item)
            self.attendance_table.setItem(row, 1, date_item)
            self.attendance_table.setItem(row, 2, time_item)

    # ── Cleanup ───────────────────────────────────────────────

    def closeEvent(self, event):
        """Clean up resources on window close."""
        self._stop_camera()
        self.db.close()
        event.accept()
