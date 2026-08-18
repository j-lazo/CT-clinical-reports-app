#!/usr/bin/env python3
"""
Clinical CT Text Annotator
==========================

Desktop PySide6 application for reviewing CSV-based clinical text labels while
scrolling through paired 3D CT volumes.

Startup workflow
----------------
1. Choose the CSV file.
2. Choose the root folder containing the CT volumes.
3. The application reads the CSV headers.
4. Select:
      - the CSV column containing the CT filename / volume identifier
      - the CSV column containing the clinical text
      - one or more CSV columns containing labels
5. Start annotating.

Supported CT inputs
-------------------
- .npy
- .npz
- .nii / .nii.gz       (requires nibabel)
- DICOM series folder  (requires pydicom)

The CT column may contain an absolute path, a path relative to the selected CT
root, a filename, or only a filename stem/ID such as "case001".

Manual reviews are saved to new columns named review_<original_label_column>.
The original label columns are never overwritten.
"""

from __future__ import annotations

import html
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyqtgraph as pg

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

DEFAULT_WINDOW_CENTER = 40
DEFAULT_WINDOW_WIDTH = 400


class DatasetSetupDialog(QDialog):
    """Startup dialog for choosing the dataset and mapping CSV columns."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Open annotation dataset")
        self.resize(760, 650)
        self.columns: list[str] = []
        self._df_preview: Optional[pd.DataFrame] = None

        root = QVBoxLayout(self)

        intro = QLabel(
            "<b>Dataset setup</b><br>"
            "Choose the annotation CSV and the folder containing the CT volumes. "
            "Then map the CSV columns to the CT identifier, clinical text, and labels."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        csv_row = QHBoxLayout()
        self.csv_edit = QLineEdit()
        self.csv_edit.setPlaceholderText("Path to annotations.csv")
        csv_browse = QPushButton("Browse…")
        csv_browse.clicked.connect(self.browse_csv)
        csv_row.addWidget(self.csv_edit, 1)
        csv_row.addWidget(csv_browse)
        root.addWidget(QLabel("CSV file"))
        root.addLayout(csv_row)

        ct_row = QHBoxLayout()
        self.ct_root_edit = QLineEdit()
        self.ct_root_edit.setPlaceholderText("Folder containing CT volumes")
        ct_browse = QPushButton("Browse…")
        ct_browse.clicked.connect(self.browse_ct_root)
        ct_row.addWidget(self.ct_root_edit, 1)
        ct_row.addWidget(ct_browse)
        root.addWidget(QLabel("CT-volume root folder"))
        root.addLayout(ct_row)

        load_headers = QPushButton("Load CSV columns")
        load_headers.clicked.connect(self.load_csv_columns)
        root.addWidget(load_headers)

        self.csv_info = QLabel("No CSV loaded yet.")
        self.csv_info.setWordWrap(True)
        self.csv_info.setStyleSheet("color: #666;")
        root.addWidget(self.csv_info)

        form = QFormLayout()
        self.image_column_combo = QComboBox()
        self.text_column_combo = QComboBox()
        form.addRow("CT filename / image column:", self.image_column_combo)
        form.addRow("Clinical text column:", self.text_column_combo)
        root.addLayout(form)

        root.addWidget(QLabel("Label columns (select one or more):"))
        self.label_list = QListWidget()
        self.label_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.label_list.setMinimumHeight(230)
        root.addWidget(self.label_list, 1)

        hint = QLabel(
            "Tip: use Ctrl/Cmd-click to select individual labels, or Shift-click "
            "to select a range. Columns starting with kw_, label_, ann_, annotation_, "
            "or target_ are preselected automatically."
        )
        hint.setStyleSheet("color: #777;")
        hint.setWordWrap(True)
        root.addWidget(hint)

        output_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Optional. Default: <input>_reviewed.csv")
        output_browse = QPushButton("Choose…")
        output_browse.clicked.connect(self.browse_output)
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(output_browse)
        root.addWidget(QLabel("Reviewed CSV output"))
        root.addLayout(output_row)

        buttons = QHBoxLayout()
        cancel = QPushButton("Cancel")
        start = QPushButton("Start annotator")
        start.setDefault(True)
        cancel.clicked.connect(self.reject)
        start.clicked.connect(self.validate_and_accept)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        root.addLayout(buttons)

    def browse_csv(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Choose annotation CSV", "", "CSV files (*.csv);;All files (*)"
        )
        if filename:
            self.csv_edit.setText(filename)
            self.load_csv_columns()

    def browse_ct_root(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Choose CT-volume root folder", ""
        )
        if folder:
            self.ct_root_edit.setText(folder)

    def browse_output(self):
        initial = ""
        if self.csv_edit.text().strip():
            csv_path = Path(self.csv_edit.text().strip())
            initial = str(csv_path.with_name(csv_path.stem + "_reviewed.csv"))
        filename, _ = QFileDialog.getSaveFileName(
            self, "Choose reviewed CSV output", initial, "CSV files (*.csv)"
        )
        if filename:
            self.output_edit.setText(filename)

    @staticmethod
    def _guess_column(columns: list[str], keywords: list[str]) -> Optional[str]:
        lower_map = {c.lower(): c for c in columns}
        for keyword in keywords:
            if keyword.lower() in lower_map:
                return lower_map[keyword.lower()]
        for column in columns:
            low = column.lower()
            if any(keyword.lower() in low for keyword in keywords):
                return column
        return None

    def load_csv_columns(self):
        csv_text = self.csv_edit.text().strip()
        if not csv_text:
            QMessageBox.warning(self, "CSV required", "Choose a CSV file first.")
            return

        csv_path = Path(csv_text)
        if not csv_path.exists():
            QMessageBox.warning(self, "CSV not found", f"The CSV file does not exist:\n{csv_path}")
            return

        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not read CSV", str(exc))
            return

        if len(df.columns) == 0:
            QMessageBox.warning(self, "Empty CSV", "The CSV has no columns.")
            return

        self._df_preview = df
        self.columns = [str(c) for c in df.columns]

        self.image_column_combo.clear()
        self.text_column_combo.clear()
        self.label_list.clear()
        self.image_column_combo.addItems(self.columns)
        self.text_column_combo.addItems(self.columns)
        self.label_list.addItems(self.columns)

        image_guess = self._guess_column(
            self.columns,
            ["volume_path", "image_path", "ct_path", "volume", "image", "filename", "file_name", "series", "study"],
        )
        text_guess = self._guess_column(
            self.columns,
            ["text", "report", "report_text", "clinical_text", "findings", "impression"],
        )
        if image_guess:
            self.image_column_combo.setCurrentText(image_guess)
        if text_guess:
            self.text_column_combo.setCurrentText(text_guess)

        likely_prefixes = ("kw_", "label_", "ann_", "annotation_", "target_")
        for i in range(self.label_list.count()):
            item = self.label_list.item(i)
            if item.text().lower().startswith(likely_prefixes):
                item.setSelected(True)

        self.csv_info.setText(
            f"Loaded {len(df):,} rows and {len(self.columns)} columns.<br>"
            f"<b>Columns:</b> {', '.join(html.escape(c) for c in self.columns)}"
        )

    def validate_and_accept(self):
        if not self.csv_edit.text().strip():
            QMessageBox.warning(self, "CSV required", "Choose a CSV file.")
            return

        if self._df_preview is None:
            self.load_csv_columns()
            if self._df_preview is None:
                return

        ct_root_text = self.ct_root_edit.text().strip()
        if not ct_root_text:
            QMessageBox.warning(self, "CT folder required", "Choose the folder containing the CT volumes.")
            return

        ct_root = Path(ct_root_text)
        if not ct_root.exists() or not ct_root.is_dir():
            QMessageBox.warning(self, "Invalid CT folder", f"This is not a valid folder:\n{ct_root}")
            return

        image_col = self.image_column_combo.currentText()
        text_col = self.text_column_combo.currentText()
        if image_col == text_col:
            QMessageBox.warning(self, "Column mapping", "The CT filename column and clinical text column must be different.")
            return

        labels = [item.text() for item in self.label_list.selectedItems()]
        if not labels:
            QMessageBox.warning(self, "Labels required", "Select at least one label column.")
            return

        if image_col in labels or text_col in labels:
            reply = QMessageBox.question(
                self,
                "Check label selection",
                "One selected label column is also being used as the image or text column. Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.accept()

    def configuration(self) -> dict:
        output_text = self.output_edit.text().strip()
        return {
            "csv_path": Path(self.csv_edit.text().strip()).resolve(),
            "ct_root": Path(self.ct_root_edit.text().strip()).resolve(),
            "image_column": self.image_column_combo.currentText(),
            "text_column": self.text_column_combo.currentText(),
            "label_columns": [item.text() for item in self.label_list.selectedItems()],
            "output_path": Path(output_text).resolve() if output_text else None,
        }


def _load_nifti(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError("NIfTI input requires nibabel. Install it with: pip install nibabel") from exc
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got shape {data.shape}")
    return np.transpose(data, (2, 1, 0)).astype(np.float32, copy=False)


def _dicom_sort_key(ds):
    try:
        return (0, float(ds.ImagePositionPatient[2]))
    except Exception:
        pass
    try:
        return (1, float(ds.SliceLocation))
    except Exception:
        pass
    try:
        return (2, int(ds.InstanceNumber))
    except Exception:
        return (3, 0)


def _load_dicom_series(folder: Path) -> np.ndarray:
    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError("DICOM input requires pydicom. Install it with: pip install pydicom") from exc

    datasets = []
    for file_path in sorted(folder.rglob("*")):
        if not file_path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=False)
        except Exception:
            continue
        if hasattr(ds, "PixelData"):
            datasets.append(ds)

    if not datasets:
        raise ValueError(f"No readable DICOM slices with PixelData found in {folder}")

    datasets.sort(key=_dicom_sort_key)
    slices = []
    expected_shape = None
    for ds in datasets:
        arr = np.asarray(ds.pixel_array, dtype=np.float32)
        if arr.ndim != 2:
            continue
        if expected_shape is None:
            expected_shape = arr.shape
        if arr.shape != expected_shape:
            continue
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        slices.append(arr * slope + intercept)

    if not slices:
        raise ValueError("DICOM files were found, but no compatible 2D slices could be decoded.")
    return np.stack(slices, axis=0)


def load_volume(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Volume does not exist: {path}")

    if path.is_dir():
        volume = _load_dicom_series(path)
    elif path.name.lower().endswith(".nii.gz") or path.suffix.lower() == ".nii":
        volume = _load_nifti(path)
    elif path.suffix.lower() == ".npy":
        volume = np.load(path)
    elif path.suffix.lower() == ".npz":
        loaded = np.load(path)
        if not loaded.files:
            raise ValueError(f"No arrays stored in {path}")
        volume = loaded[loaded.files[0]]
    else:
        raise ValueError(
            f"Unsupported volume format: {path}\nUse .npy, .npz, .nii/.nii.gz, or a DICOM series directory."
        )

    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape}")
    return volume.astype(np.float32, copy=False)


class SlicePositionWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._index = 0
        self._count = 1
        self.setMinimumHeight(155)

    def set_slice(self, index: int, count: int):
        self._index = max(0, int(index))
        self._count = max(1, int(count))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cube_w = min(190, max(100, w - 80))
        cube_h = min(100, max(65, h - 45))
        depth = 32
        left = (w - cube_w) / 2
        top = 18

        outline = QPen(QColor("#808080"))
        outline.setWidth(2)
        painter.setPen(outline)

        front = QRectF(left, top + depth, cube_w - depth, cube_h - depth)
        painter.drawRect(front)
        p1, p2, p3, p4 = front.topLeft(), front.topRight(), front.bottomRight(), front.bottomLeft()
        b1 = p1 + QPointF(depth, -depth)
        b2 = p2 + QPointF(depth, -depth)
        b3 = p3 + QPointF(depth, -depth)
        b4 = p4 + QPointF(depth, -depth)
        painter.drawLine(p1, b1)
        painter.drawLine(p2, b2)
        painter.drawLine(p3, b3)
        painter.drawLine(b1, b2)
        painter.drawLine(b2, b3)

        frac = 0.0 if self._count <= 1 else self._index / (self._count - 1)
        y_front = p1.y() + frac * (p4.y() - p1.y())
        y_back = b1.y() + frac * (b4.y() - b1.y())
        plane = QPolygonF([
            QPointF(p1.x(), y_front), QPointF(p2.x(), y_front),
            QPointF(b2.x(), y_back), QPointF(b1.x(), y_back),
        ])

        fill = QColor("#e76f51")
        fill.setAlpha(105)
        painter.setBrush(fill)
        plane_pen = QPen(QColor("#e76f51"))
        plane_pen.setWidth(2)
        painter.setPen(plane_pen)
        painter.drawPolygon(plane)

        painter.setPen(QColor("#444444"))
        painter.drawText(
            QRectF(0, h - 25, w, 20), Qt.AlignCenter,
            f"Axial slice {self._index + 1} / {self._count}"
        )


class AnnotationControl(QWidget):
    VALUES = ["Positive", "Negative", "Uncertain"]

    def __init__(self, label_name: str, original_value, parent=None):
        super().__init__(parent)
        self.label_name = label_name
        self.original_value = original_value
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        concept_label = QLabel(label_name)
        concept_label.setMinimumWidth(180)
        concept_label.setFont(QFont("", 10, QFont.Weight.DemiBold))
        original_label = QLabel(f"original: {original_value}")
        original_label.setStyleSheet("color: #777;")
        original_label.setMinimumWidth(110)
        self.combo = QComboBox()
        self.combo.addItems(self.VALUES)
        layout.addWidget(concept_label)
        layout.addWidget(original_label)
        layout.addWidget(self.combo, 1)

    @staticmethod
    def _normalize(value):
        if pd.isna(value):
            return None
        mapping = {
            "1": "Positive", "1.0": "Positive", "true": "Positive", "yes": "Positive", "positive": "Positive",
            "0": "Negative", "0.0": "Negative", "false": "Negative", "no": "Negative", "negative": "Negative",
            "?": "Uncertain", "uncertain": "Uncertain", "unknown": "Uncertain",
        }
        return mapping.get(str(value).strip().lower())

    def set_review_value(self, value):
        normalized = self._normalize(value)
        if normalized is None:
            normalized = self._normalize(self.original_value) or "Uncertain"
        self.combo.setCurrentText(normalized)

    def review_value(self):
        return self.combo.currentText()


class AnnotatorWindow(QMainWindow):
    def __init__(self, csv_path: Path, ct_root: Path, image_column: str,
                 text_column: str, label_columns: list[str],
                 output_path: Optional[Path] = None):
        super().__init__()
        self.csv_path = csv_path.resolve()
        self.ct_root = ct_root.resolve()
        self.image_column = image_column
        self.text_column = text_column
        self.label_columns = list(label_columns)
        self.df = pd.read_csv(self.csv_path)

        required = [self.image_column, self.text_column, *self.label_columns]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise KeyError(f"CSV is missing selected columns: {missing}\nAvailable columns: {list(self.df.columns)}")

        for label_col in self.label_columns:
            review_col = self._review_column(label_col)
            if review_col not in self.df.columns:
                self.df[review_col] = pd.NA

        self.output_path = (
            self.csv_path.with_name(self.csv_path.stem + "_reviewed.csv")
            if output_path is None else output_path.resolve()
        )
        self.row_index = 0
        self.volume: Optional[np.ndarray] = None
        self.current_volume_path: Optional[Path] = None
        self.annotation_controls: dict[str, AnnotationControl] = {}
        pg.setConfigOptions(imageAxisOrder="row-major")
        self._build_ui()
        self.load_row(0)

    @staticmethod
    def _review_column(label_col: str) -> str:
        safe = re.sub(r"\s+", "_", str(label_col).strip())
        return f"review_{safe}"

    def _build_ui(self):
        self.setWindowTitle("Clinical CT Text Annotator")
        self.resize(1450, 900)
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)

        nav = QHBoxLayout()
        self.prev_button = QPushButton("← Previous")
        self.next_button = QPushButton("Next →")
        self.save_next_button = QPushButton("Save && Next")
        self.case_label = QLabel()
        self.case_label.setAlignment(Qt.AlignCenter)
        self.case_label.setFont(QFont("", 11, QFont.Weight.DemiBold))
        self.prev_button.clicked.connect(self.previous_row)
        self.next_button.clicked.connect(self.next_row)
        self.save_next_button.clicked.connect(self.save_and_next)
        nav.addWidget(self.prev_button)
        nav.addStretch(1)
        nav.addWidget(self.case_label)
        nav.addStretch(1)
        nav.addWidget(self.save_next_button)
        nav.addWidget(self.next_button)
        root_layout.addLayout(nav)

        splitter = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        report_title = QLabel("Clinical report")
        report_title.setFont(QFont("", 12, QFont.Weight.Bold))
        self.report_view = QTextBrowser()
        self.report_view.setOpenExternalLinks(False)
        self.report_view.setMinimumWidth(500)
        self.report_view.setStyleSheet("QTextBrowser { font-size: 15px; line-height: 1.45; padding: 8px; }")
        annotations_title = QLabel("Manual annotation review")
        annotations_title.setFont(QFont("", 12, QFont.Weight.Bold))
        self.annotation_container = QWidget()
        self.annotation_layout = QVBoxLayout(self.annotation_container)
        self.annotation_layout.setContentsMargins(0, 0, 0, 0)
        self.annotation_layout.setAlignment(Qt.AlignTop)
        annotation_scroll = QScrollArea()
        annotation_scroll.setWidgetResizable(True)
        annotation_scroll.setWidget(self.annotation_container)
        annotation_scroll.setMinimumHeight(230)
        left_layout.addWidget(report_title)
        left_layout.addWidget(self.report_view, 3)
        left_layout.addWidget(annotations_title)
        left_layout.addWidget(annotation_scroll, 2)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        ct_title = QLabel("CT volume")
        ct_title.setFont(QFont("", 12, QFont.Weight.Bold))
        self.graphics = pg.GraphicsLayoutWidget()
        self.view_box = self.graphics.addViewBox()
        self.view_box.setAspectLocked(True)
        self.view_box.invertY(True)
        self.view_box.setMouseEnabled(x=True, y=True)
        self.image_item = pg.ImageItem()
        self.view_box.addItem(self.image_item)
        self.slice_label = QLabel("Slice")
        self.slice_label.setAlignment(Qt.AlignCenter)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(0)
        self.slice_slider.valueChanged.connect(self.on_slice_changed)

        wl_frame = QFrame()
        wl_layout = QHBoxLayout(wl_frame)
        wl_layout.setContentsMargins(0, 0, 0, 0)
        self.center_spin = QSpinBox()
        self.center_spin.setRange(-2000, 4000)
        self.center_spin.setValue(DEFAULT_WINDOW_CENTER)
        self.center_spin.valueChanged.connect(self.update_window_level)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 6000)
        self.width_spin.setValue(DEFAULT_WINDOW_WIDTH)
        self.width_spin.valueChanged.connect(self.update_window_level)
        wl_layout.addWidget(QLabel("Window center"))
        wl_layout.addWidget(self.center_spin)
        wl_layout.addSpacing(15)
        wl_layout.addWidget(QLabel("Window width"))
        wl_layout.addWidget(self.width_spin)
        wl_layout.addStretch(1)
        self.position_widget = SlicePositionWidget()
        right_layout.addWidget(ct_title)
        right_layout.addWidget(self.graphics, 5)
        right_layout.addWidget(self.slice_label)
        right_layout.addWidget(self.slice_slider)
        right_layout.addLayout(wl_layout)
        right_layout.addWidget(self.position_widget, 2)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([620, 830])
        root_layout.addWidget(splitter, 1)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #666; padding: 3px;")
        root_layout.addWidget(self.status_label)
        self.setCentralWidget(root)

    def _resolve_volume_path(self, raw_value) -> Path:
        if pd.isna(raw_value):
            raise ValueError(f"Row {self.row_index + 1}: CT/image column '{self.image_column}' is empty.")
        raw = str(raw_value).strip()
        if not raw:
            raise ValueError(f"Row {self.row_index + 1}: CT/image column '{self.image_column}' is empty.")

        supplied = Path(raw)
        if supplied.is_absolute():
            if supplied.exists():
                return supplied.resolve()
            raise FileNotFoundError(f"CT volume does not exist: {supplied}")

        direct = self.ct_root / supplied
        if direct.exists():
            return direct.resolve()

        candidates = [
            self.ct_root / f"{raw}.npy",
            self.ct_root / f"{raw}.npz",
            self.ct_root / f"{raw}.nii",
            self.ct_root / f"{raw}.nii.gz",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        raw_lower = raw.lower()
        try:
            for candidate in self.ct_root.iterdir():
                if candidate.name.lower() == raw_lower:
                    return candidate.resolve()
                if candidate.is_file():
                    stem_variants = {
                        candidate.stem.lower(),
                        candidate.name.lower().removesuffix(".nii.gz"),
                    }
                    if raw_lower in stem_variants:
                        return candidate.resolve()
        except OSError:
            pass

        raise FileNotFoundError(
            "Could not find the CT volume for this row.\n\n"
            f"CSV value: {raw}\nCT root: {self.ct_root}\n\n"
            "Tried:\n" + "\n".join(str(p) for p in [direct, *candidates])
        )

    def load_row(self, index: int):
        if not (0 <= index < len(self.df)):
            return
        self.row_index = index
        row = self.df.iloc[index]
        image_id = row[self.image_column]
        self.case_label.setText(f"Case {index + 1} / {len(self.df)}   |   {self.image_column}: {image_id}")
        self.prev_button.setEnabled(index > 0)
        self.next_button.setEnabled(index < len(self.df) - 1)
        self._load_annotations(row)
        self._render_report(row)

        try:
            volume_path = self._resolve_volume_path(row[self.image_column])
            self.status_label.setText(f"Loading: {volume_path}")
            QApplication.processEvents()
            self.volume = load_volume(volume_path)
            self.current_volume_path = volume_path
            count = int(self.volume.shape[0])
            self.slice_slider.blockSignals(True)
            self.slice_slider.setRange(0, max(0, count - 1))
            middle = max(0, count // 2)
            self.slice_slider.setValue(middle)
            self.slice_slider.blockSignals(False)
            self.on_slice_changed(middle)
            self.view_box.autoRange()
            self.status_label.setText(f"Loaded {volume_path} — shape (z, y, x) = {self.volume.shape}")
        except Exception as exc:
            self.volume = None
            self.current_volume_path = None
            self.image_item.clear()
            self.slice_slider.setRange(0, 0)
            self.slice_label.setText("CT could not be loaded")
            self.position_widget.set_slice(0, 1)
            self.status_label.setText(str(exc))

    def _clear_annotation_controls(self):
        while self.annotation_layout.count():
            item = self.annotation_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.annotation_controls.clear()

    def _load_annotations(self, row):
        self._clear_annotation_controls()
        for label_col in self.label_columns:
            control = AnnotationControl(label_col, row[label_col])
            review_col = self._review_column(label_col)
            if review_col in row.index:
                control.set_review_value(row[review_col])
            self.annotation_layout.addWidget(control)
            self.annotation_controls[label_col] = control
        self.annotation_layout.addStretch(1)

    @staticmethod
    def _is_positive(value) -> bool:
        if pd.isna(value):
            return False
        return str(value).strip().lower() in {"1", "1.0", "true", "yes", "positive"}

    @staticmethod
    def _label_to_highlight_term(label_col: str) -> str:
        value = str(label_col)
        for prefix in ("kw_", "label_", "ann_", "annotation_", "target_"):
            if value.lower().startswith(prefix):
                value = value[len(prefix):]
                break
        return value.replace("_", " ").strip()

    def _render_report(self, row):
        text = "" if pd.isna(row[self.text_column]) else str(row[self.text_column])
        terms = []
        for label_col in self.label_columns:
            if self._is_positive(row[label_col]):
                term = self._label_to_highlight_term(label_col)
                if term:
                    terms.append(term)
        terms = sorted(set(terms), key=len, reverse=True)

        if not terms:
            self.report_view.setHtml("<div style='white-space: pre-wrap;'>" + html.escape(text) + "</div>")
            return

        pattern = re.compile(r"(" + "|".join(re.escape(term) for term in terms) + r")", flags=re.IGNORECASE)
        chunks = []
        last = 0
        for match in pattern.finditer(text):
            chunks.append(html.escape(text[last:match.start()]))
            chunks.append(
                "<span style='background-color:#ffd166;font-weight:600;padding:1px 2px;'>"
                + html.escape(match.group(0)) + "</span>"
            )
            last = match.end()
        chunks.append(html.escape(text[last:]))
        self.report_view.setHtml("<div style='white-space: pre-wrap;'>" + "".join(chunks) + "</div>")

    def on_slice_changed(self, z: int):
        if self.volume is None:
            return
        z = int(np.clip(z, 0, self.volume.shape[0] - 1))
        self.image_item.setImage(self.volume[z, :, :], autoLevels=False)
        self.update_window_level()
        self.slice_label.setText(f"Slice {z + 1} / {self.volume.shape[0]}  (z index {z})")
        self.position_widget.set_slice(z, self.volume.shape[0])

    def update_window_level(self):
        if self.volume is None:
            return
        center = float(self.center_spin.value())
        width = float(self.width_spin.value())
        self.image_item.setLevels((center - width / 2.0, center + width / 2.0))

    def save_current_row(self):
        for label_col, control in self.annotation_controls.items():
            self.df.at[self.row_index, self._review_column(label_col)] = control.review_value()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(self.output_path, index=False)
        self.status_label.setText(f"Saved reviews to {self.output_path}")

    def save_and_next(self):
        self.save_current_row()
        if self.row_index < len(self.df) - 1:
            self.load_row(self.row_index + 1)
        else:
            QMessageBox.information(
                self, "Annotation complete",
                f"You reached the last row.\n\nReviews saved to:\n{self.output_path}"
            )

    def previous_row(self):
        if self.row_index > 0:
            self.load_row(self.row_index - 1)

    def next_row(self):
        if self.row_index < len(self.df) - 1:
            self.load_row(self.row_index + 1)

    def closeEvent(self, event):
        reply = QMessageBox.question(
            self,
            "Save before closing?",
            "Save the current annotations before closing?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.StandardButton.Yes:
            try:
                self.save_current_row()
            except Exception as exc:
                QMessageBox.critical(self, "Save failed", str(exc))
                event.ignore()
                return
        event.accept()


def main():
    app = QApplication(sys.argv)
    setup = DatasetSetupDialog()
    if setup.exec() != QDialog.DialogCode.Accepted:
        return 0
    config = setup.configuration()
    try:
        window = AnnotatorWindow(**config)
    except Exception as exc:
        QMessageBox.critical(None, "Could not start annotator", str(exc))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
