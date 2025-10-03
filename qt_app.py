from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtGui import QAction, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from nodule_ai.annotations import NoduleAnnotation, parse_annotation_xml
from nodule_ai.dicom import load_dicom_series
from nodule_ai.inference import analyze_nodules, infer_nodules, postprocess_nodules
from nodule_ai.model import UNet3D
from nodule_ai.trainer import TrainingConfig, train_model


class TrainingWorker(QObject):
    progress = pyqtSignal(int, int, float, float)
    message = pyqtSignal(str)
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.config = config

    def run(self) -> None:
        try:
            def callback(epoch: int, total: int, phase: str, train_loss: float | None, val_loss: float | None) -> None:
                if phase == "train":
                    self.message.emit(f"Epoch {epoch}/{total}: training...")
                else:
                    self.progress.emit(epoch, total, train_loss or 0.0, val_loss or 0.0)

            history = train_model(self.config, progress=callback)
            self.finished.emit(history)
        except Exception as exc:  # pragma: no cover - UI feedback
            self.failed.emit(str(exc))


class NoduleApp(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Lung Nodule Assistant")
        self.resize(1280, 820)

        self.volume: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self.summary: List[dict] = []

        self._init_ui()
        self.training_thread: Optional[QThread] = None
        self.training_worker: Optional[TrainingWorker] = None

    # --------- UI setup ---------
    def _init_ui(self) -> None:
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.analysis_tab = QWidget()
        self.training_tab = QWidget()
        self.tabs.addTab(self.analysis_tab, "Phân tích")
        self.tabs.addTab(self.training_tab, "Huấn luyện")

        self._build_analysis_tab()
        self._build_training_tab()
        self._setup_menu()

    def _setup_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")
        open_action = QAction("Mở thư mục DICOM", self)
        open_action.triggered.connect(self._browse_dicom_dir)
        file_menu.addAction(open_action)

    # ----- analysis tab -----
    def _build_analysis_tab(self) -> None:
        layout = QVBoxLayout()

        source_group = QGroupBox("Nguồn dữ liệu")
        source_form = QFormLayout()

        self.dicom_path_edit = QLineEdit()
        dicom_button = QPushButton("Chọn...")
        dicom_button.clicked.connect(self._browse_dicom_dir)
        dicom_box = QHBoxLayout()
        dicom_box.addWidget(self.dicom_path_edit)
        dicom_box.addWidget(dicom_button)
        dicom_container = QWidget()
        dicom_container.setLayout(dicom_box)
        source_form.addRow("Thư mục DICOM / ZIP", dicom_container)

        self.xml_path_edit = QLineEdit()
        xml_button = QPushButton("Chọn...")
        xml_button.clicked.connect(self._browse_xml_file)
        xml_box = QHBoxLayout()
        xml_box.addWidget(self.xml_path_edit)
        xml_box.addWidget(xml_button)
        xml_container = QWidget()
        xml_container.setLayout(xml_box)
        source_form.addRow("XML anot (tùy chọn)", xml_container)

        self.checkpoint_path_edit = QLineEdit()
        checkpoint_button = QPushButton("Chọn...")
        checkpoint_button.clicked.connect(self._browse_checkpoint_file)
        ck_box = QHBoxLayout()
        ck_box.addWidget(self.checkpoint_path_edit)
        ck_box.addWidget(checkpoint_button)
        ck_container = QWidget()
        ck_container.setLayout(ck_box)
        source_form.addRow("Checkpoint mô hình", ck_container)

        source_group.setLayout(source_form)

        settings_group = QGroupBox("Thiết lập")
        settings_form = QFormLayout()
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(10, 90)
        self.threshold_slider.setValue(50)
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        threshold_box = QHBoxLayout()
        threshold_box.addWidget(self.threshold_slider)
        self.threshold_label = QLabel("0.50")
        threshold_box.addWidget(self.threshold_label)
        threshold_container = QWidget()
        threshold_container.setLayout(threshold_box)
        settings_form.addRow("Ngưỡng xác suất", threshold_container)

        self.min_voxels_spin = QSpinBox()
        self.min_voxels_spin.setRange(1, 5000)
        self.min_voxels_spin.setValue(50)
        settings_form.addRow("Voxel tối thiểu", self.min_voxels_spin)
        settings_group.setLayout(settings_form)

        controls_layout = QHBoxLayout()
        controls_layout.addWidget(source_group, stretch=2)
        controls_layout.addWidget(settings_group, stretch=1)
        layout.addLayout(controls_layout)


        self.run_button = QPushButton("Phân tích")
        self.run_button.clicked.connect(self._on_run_analysis)
        layout.addWidget(self.run_button)

        self.status_label = QLabel("Chưa chạy phân tích.")
        layout.addWidget(self.status_label)

        results_group = QGroupBox("Kết quả")
        results_layout = QHBoxLayout()
        results_group.setLayout(results_layout)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "Voxel", "Z", "Y", "X", "Malignancy"])
        self.table.horizontalHeader().setStretchLastSection(True)
        results_layout.addWidget(self.table, stretch=1)

        image_panel = QVBoxLayout()
        self.image_label = QLabel("Chưa có ảnh")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image_panel.addWidget(self.image_label)

        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setEnabled(False)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._on_slice_changed)
        slice_box = QHBoxLayout()
        self.slice_label = QLabel("Lát cắt: 0")
        slice_box.addWidget(self.slice_label)
        slice_box.addWidget(self.slice_slider)
        image_panel.addLayout(slice_box)

        results_layout.addLayout(image_panel, stretch=1)
        layout.addWidget(results_group)

        self.analysis_tab.setLayout(layout)

    # ----- training tab -----
    def _build_training_tab(self) -> None:
        layout = QVBoxLayout()

        data_group = QGroupBox("Dữ liệu huấn luyện")
        data_form = QFormLayout()
        self.train_data_edit = QLineEdit()
        data_button = QPushButton("Chọn...")
        data_button.clicked.connect(self._browse_train_data)
        data_box = QHBoxLayout()
        data_box.addWidget(self.train_data_edit)
        data_box.addWidget(data_button)
        data_container = QWidget()
        data_container.setLayout(data_box)
        data_form.addRow("Thư mục dữ liệu", data_container)

        self.train_checkpoint_edit = QLineEdit(str(Path("checkpoints/unet3d.pt")))
        out_button = QPushButton("Lưu tại...")
        out_button.clicked.connect(self._browse_save_checkpoint)
        out_box = QHBoxLayout()
        out_box.addWidget(self.train_checkpoint_edit)
        out_box.addWidget(out_button)
        out_container = QWidget()
        out_container.setLayout(out_box)
        data_form.addRow("Checkpoint xuất", out_container)

        data_group.setLayout(data_form)
        layout.addWidget(data_group)

        params_group = QGroupBox("Siêu tham số")
        params_form = QGridLayout()

        params_form.addWidget(QLabel("Epoch"), 0, 0)
        self.epoch_spin = QSpinBox()
        self.epoch_spin.setRange(1, 200)
        self.epoch_spin.setValue(20)
        params_form.addWidget(self.epoch_spin, 0, 1)

        params_form.addWidget(QLabel("Batch size"), 0, 2)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 8)
        self.batch_spin.setValue(1)
        params_form.addWidget(self.batch_spin, 0, 3)

        params_form.addWidget(QLabel("Learning rate"), 1, 0)
        self.lr_edit = QLineEdit("0.001")
        params_form.addWidget(self.lr_edit, 1, 1)

        params_form.addWidget(QLabel("Val split"), 1, 2)
        self.val_edit = QLineEdit("0.2")
        params_form.addWidget(self.val_edit, 1, 3)

        params_form.addWidget(QLabel("Workers"), 2, 0)
        self.worker_spin = QSpinBox()
        self.worker_spin.setRange(0, 8)
        self.worker_spin.setValue(0)
        params_form.addWidget(self.worker_spin, 2, 1)

        params_form.addWidget(QLabel("Device"), 2, 2)
        self.device_combo = QComboBox()
        devices = ["cuda", "cpu"]
        if not torch.cuda.is_available() and "cuda" in devices:
            devices.remove("cuda")
        self.device_combo.addItems(devices)
        params_form.addWidget(self.device_combo, 2, 3)

        params_group.setLayout(params_form)
        layout.addWidget(params_group)

        self.train_button = QPushButton("Bắt đầu huấn luyện")
        self.train_button.clicked.connect(self._on_start_training)
        layout.addWidget(self.train_button)

        self.train_log = QTextEdit()
        self.train_log.setReadOnly(True)
        layout.addWidget(self.train_log)

        self.training_tab.setLayout(layout)

    # --------- helpers ---------
    def _browse_dicom_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục DICOM")
        if path:
            self.dicom_path_edit.setText(path)

    def _browse_xml_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Chọn tệp XML", filter="XML Files (*.xml)")
        if path:
            self.xml_path_edit.setText(path)

    def _browse_checkpoint_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Chọn checkpoint", filter="PyTorch checkpoint (*.pt *.pth)")
        if path:
            self.checkpoint_path_edit.setText(path)

    def _browse_train_data(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Chọn thư mục dữ liệu")
        if path:
            self.train_data_edit.setText(path)

    def _browse_save_checkpoint(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Chọn nơi lưu checkpoint",
            str(Path("checkpoints/unet3d.pt")),
            "PyTorch checkpoint (*.pt *.pth)",
        )
        if path:
            self.train_checkpoint_edit.setText(path)

    def _on_threshold_changed(self, value: int) -> None:
        self.threshold_label.setText(f"{value / 100:.2f}")

    def _on_slice_changed(self, value: int) -> None:
        self.slice_label.setText(f"Lát cắt: {value}")
        if self.volume is not None and self.mask is not None:
            pixmap = self._slice_to_pixmap(self.volume, self.mask, value)
            self.image_label.setPixmap(pixmap)

    def _on_run_analysis(self) -> None:
        dicom_path = self.dicom_path_edit.text().strip()
        if not dicom_path:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Hãy chọn thư mục DICOM hoặc file ZIP.")
            return

        xml_text = self.xml_path_edit.text().strip()
        ck_text = self.checkpoint_path_edit.text().strip()
        threshold = self.threshold_slider.value() / 100
        min_voxels = self.min_voxels_spin.value()

        try:
            self.status_label.setText("Đang xử lý...")
            QApplication.processEvents()
            volume, mask, summary = self._run_pipeline(
                Path(dicom_path),
                Path(xml_text) if xml_text else None,
                Path(ck_text) if ck_text else None,
                threshold,
                min_voxels,
            )
        except Exception as exc:  # pragma: no cover - UI feedback
            QMessageBox.critical(self, "Lỗi", str(exc))
            self.status_label.setText("Phân tích thất bại.")
            return

        self.status_label.setText(f"Phát hiện {len(summary)} nốt.")
        self.volume = volume
        self.mask = mask
        self.summary = summary

        self._populate_table(summary)
        if volume is not None and mask is not None:
            self.slice_slider.setEnabled(True)
            self.slice_slider.setMaximum(max(volume.shape[0] - 1, 0))
            self.slice_slider.setValue(volume.shape[0] // 2)
            pixmap = self._slice_to_pixmap(volume, mask, self.slice_slider.value())
            self.image_label.setPixmap(pixmap)
        else:
            self.slice_slider.setEnabled(False)
            self.image_label.setText("Không có dữ liệu ảnh.")

    def _run_pipeline(
        self,
        dicom_source: Path,
        xml_path: Optional[Path],
        checkpoint_path: Optional[Path],
        threshold: float,
        min_voxels: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], List[dict]]:
        if dicom_source.is_file() and dicom_source.suffix.lower() == ".zip":
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                with zipfile.ZipFile(dicom_source) as archive:
                    archive.extractall(tmp_path)
                volume_np, meta = load_dicom_series(tmp_path)
        else:
            volume_np, meta = load_dicom_series(dicom_source)

        annotations: List[NoduleAnnotation] = []
        if xml_path and xml_path.exists():
            annotations = parse_annotation_xml(xml_path)

        model = self._load_model(checkpoint_path)
        volume_tensor = torch.from_numpy(volume_np).unsqueeze(0)
        binary_mask = infer_nodules(model, volume_tensor, threshold=threshold)
        try:
            nodules = postprocess_nodules(binary_mask, min_voxels=min_voxels)
        except ImportError as exc:
            raise RuntimeError("Cần cài scipy để hậu xử lý.") from exc
        summary = analyze_nodules(nodules, annotations, meta)
        return volume_np, binary_mask, summary

    def _load_model(self, checkpoint_path: Optional[Path]) -> UNet3D:
        model = UNet3D()
        if checkpoint_path and checkpoint_path.exists():
            state = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
        model.eval()
        return model

    def _populate_table(self, summary: List[dict]) -> None:
        self.table.setRowCount(len(summary))
        for row, item in enumerate(summary):
            centroid = item.get("centroid") or [0.0, 0.0, 0.0]
            values = [
                item.get("detected_id"),
                item.get("voxel_count"),
                round(float(centroid[0]), 2),
                round(float(centroid[1]), 2),
                round(float(centroid[2]), 2),
                item.get("malignancy_score"),
            ]
            for col, value in enumerate(values):
                text = "" if value is None else str(value)
                self.table.setItem(row, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def _slice_to_pixmap(self, volume: np.ndarray, mask: np.ndarray, index: int) -> QPixmap:
        base = (volume[index] * 255).clip(0, 255).astype(np.uint8)
        slice_mask = mask[index].astype(bool)
        rgb = np.stack([base, base, base], axis=-1)
        rgb[slice_mask] = [255, 0, 0]
        rgb = np.ascontiguousarray(rgb)
        height, width, _ = rgb.shape
        bytes_per_line = 3 * width
        image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(image)

    def _on_start_training(self) -> None:
        if self.training_thread and self.training_thread.isRunning():
            QMessageBox.information(self, "Đang huấn luyện", "Tiến trình khác đang chạy.")
            return

        data_dir = self.train_data_edit.text().strip()
        if not data_dir:
            QMessageBox.warning(self, "Thiếu dữ liệu", "Hãy chọn thư mục LIDC.")
            return

        try:
            config = TrainingConfig(
                data_dir=Path(data_dir),
                epochs=self.epoch_spin.value(),
                batch_size=self.batch_spin.value(),
                learning_rate=float(self.lr_edit.text()),
                val_split=float(self.val_edit.text()),
                num_workers=self.worker_spin.value(),
                seed=42,
                device=self.device_combo.currentText(),
                checkpoint=Path(self.train_checkpoint_edit.text()),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Tham số sai", str(exc))
            return

        self.train_button.setEnabled(False)
        self.train_log.clear()
        self.train_log.append("Bắt đầu huấn luyện...")

        self.training_worker = TrainingWorker(config)
        self.training_thread = QThread()
        self.training_worker.moveToThread(self.training_thread)
        self.training_thread.started.connect(self.training_worker.run)
        self.training_worker.progress.connect(self._on_training_progress)
        self.training_worker.message.connect(self._append_train_log)
        self.training_worker.finished.connect(self._on_training_finished)
        self.training_worker.failed.connect(self._on_training_failed)
        self.training_worker.finished.connect(self.training_thread.quit)
        self.training_worker.failed.connect(self.training_thread.quit)
        self.training_thread.finished.connect(self._cleanup_training_thread)
        self.training_thread.start()

    def _on_training_progress(self, epoch: int, total: int, train_loss: float, val_loss: float) -> None:
        self.train_log.append(f"Epoch {epoch}/{total}: train={train_loss:.4f}, val={val_loss:.4f}")

    def _append_train_log(self, message: str) -> None:
        self.train_log.append(message)

    def _on_training_finished(self, history: dict) -> None:
        self.train_log.append("\nHoàn tất huấn luyện!")
        self.train_log.append(f"Checkpoint lưu tại: {self.train_checkpoint_edit.text()}")
        self.train_button.setEnabled(True)

    def _on_training_failed(self, error: str) -> None:
        self.train_log.append(f"Lỗi: {error}")
        QMessageBox.critical(self, "Huấn luyện thất bại", error)
        self.train_button.setEnabled(True)

    def _cleanup_training_thread(self) -> None:
        if self.training_worker:
            self.training_worker.deleteLater()
            self.training_worker = None
        if self.training_thread:
            self.training_thread.deleteLater()
            self.training_thread = None


def main() -> None:
    app = QApplication(sys.argv)
    window = NoduleApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
