"""
Disease Prediction System - Main Entry Point

Run this script to start the GUI application, or pass the --train flag to retrain models.
"""

import sys
import argparse
from train_models import train_and_evaluate


def run_gui():
    from PyQt6.QtWidgets import QApplication
    from gui import DiagnosticsGUI
    app = QApplication(sys.argv)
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

