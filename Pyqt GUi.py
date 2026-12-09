import os
import re
import sys
import traceback
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QFileDialog,
    QLineEdit,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QTextEdit,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QMessageBox,
    QProgressBar,
    QListWidget,
    QListWidgetItem,
    QSplitter,
)


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def safe_short_stem(path, max_len=28):
    """Create a short Windows-safe filename stem."""
    stem = Path(path).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    if not stem:
        stem = "image"
    return stem[:max_len]


def bgr_array_to_pixmap(bgr_image):
    """Convert OpenCV BGR numpy image to QPixmap. Must be called on the GUI thread."""
    if bgr_image is None:
        return QPixmap()
    if not isinstance(bgr_image, np.ndarray):
        return QPixmap()

    if len(bgr_image.shape) == 2:
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2RGB)
    else:
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    rgb_image = np.ascontiguousarray(rgb_image)
    height, width, channels = rgb_image.shape
    bytes_per_line = channels * width
    q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(q_image)


class BatchDetectionWorker(QObject):
    log = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    item_done = pyqtSignal(dict)
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, model_path, image_paths, conf, device, output_dir):
        super().__init__()
        self.model_path = str(model_path)
        self.image_paths = [str(p) for p in image_paths]
        self.conf = float(conf)
        self.device = str(device)
        self.output_dir = str(output_dir)
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True
        self.log.emit("Stop requested. Finishing current image...")

    def _load_model_class(self):
        try:
            from ultralytics import YOLOv10
            return YOLOv10
        except Exception:
            from ultralytics import YOLO
            return YOLO

    def run(self):
        try:
            model_path = Path(self.model_path)
            output_dir = Path(self.output_dir)

            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            if not self.image_paths:
                raise ValueError("No images were selected.")

            output_dir.mkdir(parents=True, exist_ok=True)

            self.log.emit(f"Loading model: {model_path}")
            ModelClass = self._load_model_class()
            model = ModelClass(str(model_path))

            total_images = len(self.image_paths)
            grand_counts = Counter()
            grand_total = 0
            processed = 0
            saved_files = []

            self.log.emit(f"Selected images: {total_images}")
            self.log.emit(f"Confidence: {self.conf}")
            self.log.emit(f"Device: {self.device}")
            self.log.emit(f"Output folder: {output_dir.resolve()}")

            for idx, image_path_str in enumerate(self.image_paths, start=1):
                if self._stop_requested:
                    break

                image_path = Path(image_path_str)
                if not image_path.exists():
                    self.log.emit(f"Skipped missing file: {image_path}")
                    self.progress.emit(idx, total_images)
                    continue

                self.log.emit(f"[{idx}/{total_images}] Detecting: {image_path.name}")

                results = model(
                    source=str(image_path),
                    conf=self.conf,
                    device=self.device,
                    save=False,
                    show=False,
                    stream=False,
                    verbose=False,
                )

                if not results:
                    self.log.emit(f"No result returned for: {image_path.name}")
                    self.progress.emit(idx, total_images)
                    continue

                result = results[0]
                annotated_bgr = result.plot()
                if annotated_bgr is None:
                    self.log.emit(f"Could not annotate: {image_path.name}")
                    self.progress.emit(idx, total_images)
                    continue

                names = getattr(result, "names", {}) or getattr(model, "names", {}) or {}
                counts = Counter()
                total_detections = 0
                boxes = getattr(result, "boxes", None)

                if boxes is not None and getattr(boxes, "cls", None) is not None:
                    class_ids = boxes.cls.detach().cpu().numpy().astype(int).tolist()
                    total_detections = len(class_ids)
                    for class_id in class_ids:
                        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
                        counts[class_name] += 1
                        grand_counts[class_name] += 1
                    grand_total += total_detections

                # Keep filenames short so the after-image preview works reliably on Windows.
                short_name = safe_short_stem(image_path)
                out_path = output_dir / f"detected_{idx:04d}_{short_name}.jpg"

                save_ok = cv2.imwrite(str(out_path), annotated_bgr)
                if not save_ok:
                    raise RuntimeError(f"Could not save detected image: {out_path}")

                saved_files.append(str(out_path.resolve()))
                processed += 1

                self.item_done.emit(
                    {
                        "image_path": str(image_path.resolve()),
                        "output_path": str(out_path.resolve()),
                        "annotated_bgr": annotated_bgr,
                        "counts": dict(counts),
                        "total_detections": total_detections,
                    }
                )
                self.progress.emit(idx, total_images)

            self.finished.emit(
                {
                    "processed_images": processed,
                    "requested_images": total_images,
                    "stopped": self._stop_requested,
                    "grand_total": grand_total,
                    "grand_counts": dict(grand_counts),
                    "saved_files": saved_files,
                    "output_dir": str(output_dir.resolve()),
                }
            )

        except Exception:
            self.failed.emit(traceback.format_exc())


class MultiImageBeforeAfterGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.thread = None
        self.worker = None
        self.image_items = []
        self.current_output_dir = ""
        self.setWindowTitle("YOLOv10 Multi-Image Detection - Before / After")
        self.setMinimumSize(1480, 860)
        self.build_ui()

    def build_ui(self):
        title = QLabel("YOLOv10 Multi-Image Detection GUI")
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("Select one image, many images, or a full folder — then compare Before vs After in the GUI.")
        subtitle.setAlignment(Qt.AlignCenter)

        self.model_edit = QLineEdit(str(Path("runs/train/exp16/weights/best.pt")))
        self.model_edit.setMinimumWidth(380)
        self.model_edit.setMinimumHeight(32)
        model_btn = QPushButton("Browse Model")
        model_btn.setMinimumWidth(130)
        model_btn.setMinimumHeight(32)
        model_btn.clicked.connect(self.browse_model)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setMinimumWidth(120)
        self.conf_spin.setMinimumHeight(32)
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.45)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(120)
        self.device_combo.setMinimumHeight(32)
        self.device_combo.addItems(["cpu", "0", "cuda"])

        self.output_edit = QLineEdit(str(Path("runs/detect_gui/multi_image_before_after")))
        self.output_edit.setMinimumWidth(380)
        self.output_edit.setMinimumHeight(32)
        output_btn = QPushButton("Choose Output Folder")
        output_btn.setMinimumWidth(150)
        output_btn.setMinimumHeight(32)
        output_btn.clicked.connect(self.browse_output_folder)

        settings_box = QGroupBox("Detection Settings")
        settings_grid = QGridLayout()
        settings_grid.setHorizontalSpacing(12)
        settings_grid.setVerticalSpacing(10)
        settings_grid.setColumnStretch(1, 1)
        settings_grid.setColumnStretch(3, 1)
        settings_grid.addWidget(QLabel("Model weights (.pt):"), 0, 0)
        settings_grid.addWidget(self.model_edit, 0, 1)
        settings_grid.addWidget(model_btn, 0, 2)

        settings_grid.addWidget(QLabel("Confidence:"), 1, 0)
        settings_grid.addWidget(self.conf_spin, 1, 1)
        settings_grid.addWidget(QLabel("Device:"), 1, 2)
        settings_grid.addWidget(self.device_combo, 1, 3)

        settings_grid.addWidget(QLabel("Output folder:"), 2, 0)
        settings_grid.addWidget(self.output_edit, 2, 1, 1, 2)
        settings_grid.addWidget(output_btn, 2, 3)
        settings_box.setLayout(settings_grid)

        self.add_images_btn = QPushButton("Add Photo(s)")
        self.add_images_btn.setMinimumHeight(34)
        self.add_images_btn.clicked.connect(self.add_images)

        self.add_folder_btn = QPushButton("Add Folder")
        self.add_folder_btn.setMinimumHeight(34)
        self.add_folder_btn.clicked.connect(self.add_folder)

        self.clear_btn = QPushButton("Clear List")
        self.clear_btn.setMinimumHeight(34)
        self.clear_btn.clicked.connect(self.clear_images)

        source_btn_row = QHBoxLayout()
        source_btn_row.addWidget(self.add_images_btn)
        source_btn_row.addWidget(self.add_folder_btn)
        source_btn_row.addWidget(self.clear_btn)

        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self.show_selected_item)

        source_box = QGroupBox("Selected Images")
        source_layout = QVBoxLayout()
        source_layout.addLayout(source_btn_row)
        source_layout.addWidget(self.image_list)
        source_box.setLayout(source_layout)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.addWidget(settings_box)
        left_layout.addWidget(source_box)

        self.before_label = QLabel("Before image will appear here")
        self.before_label.setAlignment(Qt.AlignCenter)
        self.before_label.setMinimumSize(420, 420)
        self.before_label.setStyleSheet("border: 1px solid #bcbcbc; background: #fafafa;")

        self.after_label = QLabel("After detection image will appear here")
        self.after_label.setAlignment(Qt.AlignCenter)
        self.after_label.setMinimumSize(420, 420)
        self.after_label.setStyleSheet("border: 1px solid #bcbcbc; background: #fafafa;")

        before_title = QLabel("Before")
        before_title.setAlignment(Qt.AlignCenter)
        before_title.setFont(QFont("Arial", 12, QFont.Bold))

        after_title = QLabel("After Detection")
        after_title.setAlignment(Qt.AlignCenter)
        after_title.setFont(QFont("Arial", 12, QFont.Bold))

        before_layout = QVBoxLayout()
        before_layout.addWidget(before_title)
        before_layout.addWidget(self.before_label)

        after_layout = QVBoxLayout()
        after_layout.addWidget(after_title)
        after_layout.addWidget(self.after_label)

        preview_box = QGroupBox("Before / After Preview")
        preview_layout = QHBoxLayout()
        preview_layout.addLayout(before_layout)
        preview_layout.addLayout(after_layout)
        preview_box.setLayout(preview_layout)

        self.result_label = QLabel("No detection result yet.")
        self.result_label.setWordWrap(True)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(preview_box)
        right_layout.addWidget(self.result_label)

        splitter = QSplitter()
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([520, 940])

        self.run_btn = QPushButton("Run Detection")
        self.run_btn.setMinimumHeight(40)
        self.run_btn.clicked.connect(self.start_detection)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_detection)

        self.open_output_btn = QPushButton("Open Output Folder")
        self.open_output_btn.setMinimumHeight(40)
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self.open_output_folder)

        control_row = QHBoxLayout()
        control_row.addWidget(self.run_btn)
        control_row.addWidget(self.stop_btn)
        control_row.addWidget(self.open_output_btn)

        self.progress = QProgressBar()
        self.progress.setMinimum(0)
        self.progress.setMaximum(100)
        self.progress.setValue(0)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(180)
        self.log_text.setMinimumHeight(170)

        main_layout = QVBoxLayout(self)
        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)
        main_layout.addWidget(splitter)
        main_layout.addLayout(control_row)
        main_layout.addWidget(self.progress)
        main_layout.addWidget(QLabel("Log"))
        main_layout.addWidget(self.log_text)

    def log(self, message):
        self.log_text.append(message)

    def browse_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select model file", "", "PyTorch Model (*.pt)")
        if file_path:
            self.model_edit.setText(file_path)

    def browse_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select output folder")
        if folder:
            self.output_edit.setText(folder)

    def add_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select one or more photos",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        )
        if files:
            self._add_unique_images(files)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select folder containing images")
        if not folder:
            return

        files = []
        for p in sorted(Path(folder).iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(str(p.resolve()))

        if not files:
            QMessageBox.information(self, "No images", "No supported images were found in this folder.")
            return

        self._add_unique_images(files)

    def _add_unique_images(self, file_paths):
        existing = {item["original_path"] for item in self.image_items}
        added = 0

        for file_path in file_paths:
            full = str(Path(file_path).resolve())
            if full in existing:
                continue

            entry = {
                "original_path": full,
                "output_path": "",
                "after_pixmap": QPixmap(),
                "counts": {},
                "total_detections": 0,
                "done": False,
            }
            self.image_items.append(entry)

            list_item = QListWidgetItem(Path(full).name)
            list_item.setToolTip(full)
            self.image_list.addItem(list_item)
            existing.add(full)
            added += 1

        if added:
            self.log(f"Added {added} image(s). Total selected: {len(self.image_items)}")
            if self.image_list.count() > 0 and self.image_list.currentRow() == -1:
                self.image_list.setCurrentRow(0)

    def clear_images(self):
        if self.thread is not None:
            QMessageBox.warning(self, "Busy", "Please stop detection first.")
            return

        self.image_items.clear()
        self.image_list.clear()
        self.before_label.clear()
        self.after_label.clear()
        self.before_label.setText("Before image will appear here")
        self.after_label.setText("After detection image will appear here")
        self.result_label.setText("No detection result yet.")
        self.progress.setValue(0)
        self.log("Image list cleared.")

    def set_preview_from_path(self, label, image_path, missing_text):
        label.clear()
        if not image_path or not Path(image_path).exists():
            label.setText(missing_text)
            return

        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            label.setText("Could not load image preview.")
            return

        self.set_preview_from_pixmap(label, pixmap)

    def set_preview_from_pixmap(self, label, pixmap):
        label.clear()
        if pixmap is None or pixmap.isNull():
            label.setText("Could not load image preview.")
            return

        scaled = pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        row = self.image_list.currentRow()
        if 0 <= row < len(self.image_items):
            self.show_selected_item(row)

    def show_selected_item(self, row):
        if row < 0 or row >= len(self.image_items):
            return

        item = self.image_items[row]
        self.set_preview_from_path(self.before_label, item["original_path"], "Before image not found.")

        if item["done"]:
            if not item["after_pixmap"].isNull():
                self.set_preview_from_pixmap(self.after_label, item["after_pixmap"])
            else:
                self.set_preview_from_path(self.after_label, item["output_path"], "After image not found.")

            counts_text = ", ".join([f"{k}: {v}" for k, v in item["counts"].items()]) or "No detections"
            self.result_label.setText(
                f"File: {Path(item['original_path']).name}\n"
                f"Detections: {item['total_detections']}\n"
                f"Classes: {counts_text}\n"
                f"Saved to: {item['output_path']}"
            )
        else:
            self.after_label.clear()
            self.after_label.setText("Detection not run yet for this image")
            self.result_label.setText(f"File: {Path(item['original_path']).name}\nStatus: Waiting for detection.")

    def start_detection(self):
        model_path = self.model_edit.text().strip()
        output_dir = self.output_edit.text().strip()
        conf = self.conf_spin.value()
        device = self.device_combo.currentText()
        image_paths = [item["original_path"] for item in self.image_items]

        if not model_path:
            QMessageBox.warning(self, "Missing model", "Please select a model file (.pt).")
            return
        if not Path(model_path).exists():
            QMessageBox.warning(self, "Invalid model", "Selected model file does not exist.")
            return
        if not image_paths:
            QMessageBox.warning(self, "No images", "Please add one image, multiple images, or a folder first.")
            return
        if not output_dir:
            QMessageBox.warning(self, "Missing output folder", "Please choose an output folder.")
            return

        for item in self.image_items:
            item["output_path"] = ""
            item["after_pixmap"] = QPixmap()
            item["counts"] = {}
            item["total_detections"] = 0
            item["done"] = False

        for idx in range(self.image_list.count()):
            path = self.image_items[idx]["original_path"]
            self.image_list.item(idx).setText(Path(path).name)

        self.progress.setValue(0)
        self.log_text.clear()
        self.log("Detection started...")
        self.current_output_dir = output_dir

        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.open_output_btn.setEnabled(False)
        self.add_images_btn.setEnabled(False)
        self.add_folder_btn.setEnabled(False)
        self.clear_btn.setEnabled(False)

        self.thread = QThread()
        self.worker = BatchDetectionWorker(model_path, image_paths, conf, device, output_dir)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.log)
        self.worker.progress.connect(self.on_progress)
        self.worker.item_done.connect(self.on_item_done)
        self.worker.finished.connect(self.on_detection_finished)
        self.worker.failed.connect(self.on_detection_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.cleanup_thread)

        self.thread.start()

    def stop_detection(self):
        if self.worker is not None:
            self.worker.stop()
            self.stop_btn.setEnabled(False)

    def on_progress(self, current, total):
        if total <= 0:
            self.progress.setValue(0)
            return
        self.progress.setValue(int((current / total) * 100))

    def on_item_done(self, data):
        image_path = data.get("image_path", "")
        annotated_bgr = data.get("annotated_bgr", None)
        after_pixmap = bgr_array_to_pixmap(annotated_bgr)

        for idx, item in enumerate(self.image_items):
            if item["original_path"] == image_path:
                item["output_path"] = data.get("output_path", "")
                item["after_pixmap"] = after_pixmap
                item["counts"] = data.get("counts", {})
                item["total_detections"] = data.get("total_detections", 0)
                item["done"] = True

                list_item = self.image_list.item(idx)
                if list_item is not None:
                    list_item.setText(f"✓ {Path(image_path).name}")

                if self.image_list.currentRow() == idx:
                    self.show_selected_item(idx)
                break

    def on_detection_finished(self, summary):
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.open_output_btn.setEnabled(True)
        self.add_images_btn.setEnabled(True)
        self.add_folder_btn.setEnabled(True)
        self.clear_btn.setEnabled(True)

        processed = summary.get("processed_images", 0)
        requested = summary.get("requested_images", 0)
        stopped = summary.get("stopped", False)
        grand_total = summary.get("grand_total", 0)
        grand_counts = summary.get("grand_counts", {})
        output_dir = summary.get("output_dir", self.current_output_dir)
        self.current_output_dir = output_dir

        counts_text = ", ".join([f"{k}: {v}" for k, v in grand_counts.items()]) or "No detections"
        finish_msg = (
            f"Detection finished. Processed {processed}/{requested} image(s).\n"
            f"Total detections: {grand_total}\n"
            f"Classes: {counts_text}\n"
            f"Output folder: {output_dir}"
        )
        if stopped:
            finish_msg = "Detection stopped by user.\n" + finish_msg

        self.log(finish_msg.replace("\n", " "))

        current_row = self.image_list.currentRow()
        if self.image_list.count() > 0 and current_row == -1:
            self.image_list.setCurrentRow(0)
        elif self.image_list.count() > 0:
            self.show_selected_item(current_row)

        QMessageBox.information(self, "Finished", finish_msg)

    def on_detection_failed(self, error_text):
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.open_output_btn.setEnabled(bool(self.current_output_dir))
        self.add_images_btn.setEnabled(True)
        self.add_folder_btn.setEnabled(True)
        self.clear_btn.setEnabled(True)
        self.log("Detection failed.")
        self.log(error_text)
        QMessageBox.critical(self, "Error", error_text)

    def cleanup_thread(self):
        if self.worker is not None:
            self.worker.deleteLater()
        if self.thread is not None:
            self.thread.deleteLater()
        self.worker = None
        self.thread = None

    def open_output_folder(self):
        path = self.current_output_dir or self.output_edit.text().strip()
        if not path:
            QMessageBox.information(self, "No folder", "No output folder available yet.")
            return

        output_dir = Path(path)
        if not output_dir.exists():
            QMessageBox.information(self, "Missing folder", f"Output folder not found:\n{output_dir}")
            return

        if sys.platform.startswith("win"):
            os.startfile(str(output_dir))
        elif sys.platform == "darwin":
            os.system(f'open "{output_dir}"')
        else:
            os.system(f'xdg-open "{output_dir}"')


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MultiImageBeforeAfterGUI()
    window.show()
    sys.exit(app.exec_())
