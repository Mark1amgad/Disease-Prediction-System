"""
Disease Prediction System - Main Entry Point

Run this script to start the GUI application, or pass the --train flag to retrain models.
"""

import sys
import argparse
from train_models import train_and_evaluate


def run_gui():
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QIcon
    from gui import DiagnosticsGUI
    import os

    # Tell Windows this is a distinct app so it shows the correct taskbar icon
    # (without this, Windows groups it under the generic Python/bootloader process)
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "DiseasePredictionSystem.App.1"
        )
    except Exception:
        pass  # Non-Windows or unavailable — safe to ignore

    app = QApplication(sys.argv)

    # Set application icon (shows on taskbar and window title bar)
    if getattr(sys, 'frozen', False):
        # Running as compiled EXE — icon is next to the executable
        base_dir = os.path.dirname(sys.executable)
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    icon_path = os.path.join(base_dir, "1000308059.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = DiagnosticsGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Disease Prediction System")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the machine learning models instead of launching GUI"
    )
    args = parser.parse_args()

    if args.train:
        train_and_evaluate()
    else:
        run_gui()

