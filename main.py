"""
TrueSight — AI-Powered CCTV Attendance System
Entry point for the application.
"""

import sys
import os

# Determine paths for PyInstaller bundle vs normal run
if getattr(sys, 'frozen', False):
    app_dir = os.path.dirname(sys.executable)
    bundle_dir = getattr(sys, '_MEIPASS', app_dir)
else:
    app_dir = os.path.dirname(os.path.abspath(__file__))
    bundle_dir = app_dir

os.environ["BUNDLE_DIR"] = bundle_dir
os.chdir(app_dir)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont, QIcon
from gui import TrueSightDashboard


def main():
    try:
        app = QApplication(sys.argv)
        app.setApplicationName("TrueSight")
        app.setStyle("Fusion")

        # Set default font
        font = QFont("Segoe UI", 10)
        app.setFont(font)

        # Set application icon (title bar icon)
        bundle_dir = os.environ.get("BUNDLE_DIR", "")
        icon_path = os.path.join(bundle_dir, "logo.ico") if bundle_dir else "logo.ico"
        app.setWindowIcon(QIcon(icon_path))

        window = TrueSightDashboard()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        import traceback
        with open("crash_log.txt", "w") as f:
            f.write(f"Crash occurred:\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
