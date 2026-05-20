import sys
import os
import pandas as pd
import joblib
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QScrollArea, QFrame, QMessageBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QIcon

class PredictionWorker(QThread):
    """Runs model prediction in a background thread to keep the GUI responsive."""
    result_ready = pyqtSignal(str, bool)   # (status_text, is_positive)
    error_occurred = pyqtSignal(str)

    def __init__(self, model, df, label_encoder):
        super().__init__()
        self.model = model
        self.df = df
        self.label_encoder = label_encoder

    def run(self):
        try:
            probabilities = self.model.predict_proba(self.df)[0]
            prob_list = list(probabilities)
            max_prob = max(prob_list)
            pred_idx = prob_list.index(max_prob)
            confidence = max_prob * 100
            prediction_label = self.label_encoder.inverse_transform([pred_idx])[0]

            is_positive = (prediction_label != "N")
            if is_positive:
                status = f"Diagnosis: POSITIVE (مريض/إيجابي)\n\nDetected Disease Subtype: {prediction_label}\nConfidence Score: {confidence:.2f}%"
            else:
                status = f"Diagnosis: NEGATIVE (سليم/سلبي)\n\nPatient is Normal\nConfidence Score: {confidence:.2f}%"

            self.result_ready.emit(status, is_positive)
        except Exception as e:
            self.error_occurred.emit(str(e))


class DiagnosticsGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Disease Prediction System")
        self.resize(850, 750)
        self._worker = None   # keep reference to prevent GC

        # Set window icon (top-left title bar)
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        icon_path = os.path.join(base_dir, "1000308059.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.setup_ui()
        self.load_models()

    def setup_ui(self):
        # Apply modern dark theme styles
        self.setStyleSheet("""
            QMainWindow { background-color: #121212; }
            QLabel { color: #E0E0E0; font-size: 14px; font-weight: 500; font-family: 'Segoe UI'; }
            QComboBox, QDoubleSpinBox { 
                background-color: #1E1E1E; 
                color: #FFFFFF; 
                border: 1px solid #333333; 
                border-radius: 4px; 
                padding: 6px; 
                font-size: 14px; 
            }
            QComboBox:focus, QDoubleSpinBox:focus {
                border: 1px solid #007ACC;
            }
            QPushButton {
                background-color: #007ACC;
                color: white;
                border: none;
                border-radius: 6px;
                padding: 12px 24px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #005A9E; }
            QScrollArea { border: none; background-color: transparent; }
            QScrollArea > QWidget > QWidget { background-color: transparent; }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # Title
        title = QLabel("Disease Prediction System: KNN vs XGBoost")
        title.setStyleSheet("font-size: 26px; font-weight: bold; color: #4FC3F7; margin-bottom: 10px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title)

        # Subtitle
        subtitle = QLabel("Please input the patient's data below for diagnostic simulation")
        subtitle.setStyleSheet("font-size: 14px; color: #888888; margin-bottom: 10px;")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(subtitle)

        # Scroll Area for 32 inputs
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        self.grid_layout = QGridLayout(scroll_content)
        self.grid_layout.setHorizontalSpacing(40)
        self.grid_layout.setVerticalSpacing(15)
        
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)

        # Footer Actions
        footer = QHBoxLayout()
        
        model_label = QLabel("Select Model Engine:")
        model_label.setStyleSheet("font-weight: bold; color: #BBBBBB;")
        self.model_selector = QComboBox()
        self.model_selector.addItems(["XGBoost", "KNN"])
        self.model_selector.setMinimumWidth(150)
        
        self.random_btn = QPushButton("Random Patient")
        self.random_btn.setStyleSheet("""
            QPushButton { background-color: #8E24AA; color: white; border-radius: 6px; padding: 12px 24px; font-size: 16px; font-weight: bold; }
            QPushButton:hover { background-color: #AB47BC; }
        """)
        self.random_btn.clicked.connect(self.populate_random)
        
        self.predict_btn = QPushButton("Predict Diagnosis")
        self.predict_btn.clicked.connect(self.run_prediction)

        footer.addWidget(model_label)
        footer.addWidget(self.model_selector)
        footer.addStretch()
        footer.addWidget(self.random_btn)
        footer.addWidget(self.predict_btn)
        main_layout.addLayout(footer)

        # Result display
        self.result_label = QLabel("Awaiting input to generate prediction...")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("font-size: 18px; color: #888888; margin-top: 15px; padding: 20px; background-color: #1A1A1A; border-radius: 8px; border: 1px dashed #333333;")
        main_layout.addWidget(self.result_label)

    def load_models(self):
        try:
            if getattr(sys, 'frozen', False):
                # Running as a bundled executable, models folder should be next to the exe
                current_dir = os.path.dirname(sys.executable)
            else:
                # Running as a normal Python script
                current_dir = os.path.dirname(os.path.abspath(__file__))

            models_dir = os.path.join(current_dir, "models")
            
            self.knn_model = joblib.load(os.path.join(models_dir, "knn_model.pkl"))
            self.xgb_model = joblib.load(os.path.join(models_dir, "xgb_model.pkl"))
            self.label_encoder = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))
            self.schema = joblib.load(os.path.join(models_dir, "gui_schema.pkl"))
            
            self.build_inputs()
        except Exception as e:
            QMessageBox.critical(self, "Error Loading Models", f"Could not load the predictive models. Please make sure train_models.py successfully generated the 'models' directory.\n\nDetails: {str(e)}")

    def build_inputs(self):
        self.inputs = {}
        row = 0
        col = 0
        
        # Build layout dynamically based on schema extracted from dataset
        for feature, info in self.schema.items():
            friendly_name = feature.replace("_", " ").title()
            label = QLabel(friendly_name + ":")
            
            if info["type"] == "numeric":
                widget = QDoubleSpinBox()
                widget.setRange(0, 50000) # Large generic bounds for numeric traits
                widget.setDecimals(2)
            else:
                widget = QComboBox()
                # Sort categories but handle different types safely
                cats = [str(v) for v in info["values"]]
                widget.addItems(sorted(cats))
                
            self.grid_layout.addWidget(label, row, col * 2)
            self.grid_layout.addWidget(widget, row, col * 2 + 1)
            self.inputs[feature] = widget
            
            # Flow into 2 columns
            col += 1
            if col > 1:
                col = 0
                row += 1

    def run_prediction(self):
        # Prevent double-click while a prediction is already running
        if self._worker and self._worker.isRunning():
            return

        # 1. Gather all dynamic input fields
        data = {}
        for feature, widget in self.inputs.items():
            if isinstance(widget, QDoubleSpinBox):
                data[feature] = widget.value()
            else:
                data[feature] = widget.currentText()

        df = pd.DataFrame([data])

        # 2. Select model
        model = self.xgb_model if self.model_selector.currentText() == "XGBoost" else self.knn_model

        # 3. Show loading state and disable button
        self.predict_btn.setEnabled(False)
        self.predict_btn.setText("Predicting...")
        self.result_label.setText("Running prediction, please wait...")
        self.result_label.setStyleSheet("font-size: 18px; color: #888888; margin-top: 15px; padding: 20px; background-color: #1A1A1A; border-radius: 8px; border: 1px dashed #333333;")

        # 4. Run prediction in background thread
        self._worker = PredictionWorker(model, df, self.label_encoder)
        self._worker.result_ready.connect(self._on_prediction_done)
        self._worker.error_occurred.connect(self._on_prediction_error)
        self._worker.start()

    def _on_prediction_done(self, status, is_positive):
        """Called from the main thread when background prediction finishes."""
        if is_positive:
            self.result_label.setStyleSheet("font-size: 20px; color: #FF5252; margin-top: 15px; padding: 20px; background-color: #331010; border-radius: 8px; font-weight: bold; border: 2px solid #661010;")
        else:
            self.result_label.setStyleSheet("font-size: 20px; color: #76FF03; margin-top: 15px; padding: 20px; background-color: #103310; border-radius: 8px; font-weight: bold; border: 2px solid #106610;")
        self.result_label.setText(status)
        self.predict_btn.setEnabled(True)
        self.predict_btn.setText("Predict Diagnosis")

    def _on_prediction_error(self, error_msg):
        """Called from the main thread if prediction raised an exception."""
        QMessageBox.critical(self, "Prediction Error", f"An error occurred during prediction:\n\n{error_msg}")
        self.predict_btn.setEnabled(True)
        self.predict_btn.setText("Predict Diagnosis")
        self.result_label.setText("Awaiting input to generate prediction...")
        self.result_label.setStyleSheet("font-size: 18px; color: #888888; margin-top: 15px; padding: 20px; background-color: #1A1A1A; border-radius: 8px; border: 1px dashed #333333;")

    def populate_random(self):
        import random
        for feature, widget in self.inputs.items():
            if isinstance(widget, QDoubleSpinBox):
                if feature == "age": val = random.randint(18, 90)
                elif feature == "bmi": val = random.uniform(15, 45)
                elif feature == "glucose": val = random.uniform(70, 200)
                elif feature == "HbA1c_level": val = random.uniform(4.0, 10.0)
                elif feature in ["cholesterol", "triglycerides"]: val = random.uniform(100, 300)
                elif feature in ["hdl", "ldl"]: val = random.uniform(20, 150)
                elif "bp" in feature: val = random.uniform(60, 180)
                elif feature == "heart_rate": val = random.uniform(50, 120)
                elif feature == "sleep_hours": val = random.uniform(3, 12)
                else: val = random.uniform(0, 100)
                widget.setValue(val)
            else:
                options = [widget.itemText(i) for i in range(widget.count())]
                if options:
                    widget.setCurrentText(random.choice(options))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DiagnosticsGUI()
    window.show()
    sys.exit(app.exec())
