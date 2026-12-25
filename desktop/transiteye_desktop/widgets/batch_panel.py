"""Sector batch processing view and control panel."""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from transiteye_desktop import theme


class BatchPanel(QWidget):
    """Sector batch job configuration, progress tracking, and results browser."""

    start_batch_requested = pyqtSignal(str, str, int)  # source_path, device, workers
    cancel_batch_requested = pyqtSignal()
    control_requested = pyqtSignal(str, str)
    resume_requested = pyqtSignal(str, int)
    inspect_requested = pyqtSignal(str, int)
    open_bundle_requested = pyqtSignal(str)  # bundle_path

    HEADERS = ["Target", "Status", "Signals", "Result folder", "Error"]
    STATUS_COLORS = {"completed": theme.GOOD, "failed": theme.BAD, "running": theme.MODEL}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.setSpacing(10)

        layout.addWidget(theme.label("Analyze many light curves", "heading"))
        new_job = QHBoxLayout()
        self.txt_source = QLineEdit()
        self.txt_source.setPlaceholderText("Folder of light curves (*_lc.fits), a JSON manifest, or one FITS file")
        self.txt_source.setAccessibleName("Batch source")
        self.btn_browse = QPushButton("Choose file…")
        self.btn_browse.clicked.connect(self._browse_source)
        self.btn_browse_folder = QPushButton("Choose folder…")
        self.btn_browse_folder.clicked.connect(self._browse_folder)
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cuda", "cpu"])
        self.combo_device.setAccessibleName("Batch device")
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(1, 32)
        self.spin_workers.setValue(4)
        self.spin_workers.setAccessibleName("Parallel workers")
        self.btn_start = QPushButton("Start batch")
        self.btn_start.setProperty("role", "primary")
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_cancel = QPushButton("Cancel batch")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_batch_requested)
        new_job.addWidget(self.txt_source, stretch=1)
        for widget in (
            self.btn_browse, self.btn_browse_folder, theme.label("Device", "muted"), self.combo_device,
            theme.label("Workers", "muted"), self.spin_workers, self.btn_start, self.btn_cancel,
        ):
            new_job.addWidget(widget)
        layout.addLayout(new_job)
        self.lbl_search_options = theme.label(
            "New jobs use the period range and classifier choice from the Target tab.", "muted", wrap=True)
        layout.addWidget(self.lbl_search_options)

        layout.addSpacing(10)
        layout.addWidget(theme.label("Continue a saved job", "heading"))
        job_controls = QHBoxLayout()
        self.txt_job_id = QLineEdit()
        self.txt_job_id.setPlaceholderText("Job ID, filled in when you start a batch")
        self.txt_job_id.setAccessibleName("Batch job ID")
        job_controls.addWidget(self.txt_job_id, stretch=1)
        self.btn_inspect = QPushButton("Load job")
        self.btn_inspect.clicked.connect(self._load_job)
        job_controls.addWidget(self.btn_inspect)
        for action, text in (("pause", "Pause"), ("cancel", "Cancel"), ("retry", "Retry failed")):
            button = QPushButton(text)
            button.clicked.connect(
                lambda _checked=False, name=action: self.control_requested.emit(name, self.txt_job_id.text().strip()))
            job_controls.addWidget(button)
        self.btn_resume = QPushButton("Resume")
        self.btn_resume.clicked.connect(
            lambda: self.resume_requested.emit(self.txt_job_id.text().strip(), self.spin_workers.value()))
        job_controls.addWidget(self.btn_resume)
        layout.addLayout(job_controls)

        layout.addSpacing(10)
        progress = QHBoxLayout()
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setFixedHeight(8)
        self.lbl_stats = theme.label("No batch is running.")
        progress.addWidget(self.prog_bar, stretch=1)
        progress.addWidget(self.lbl_stats)
        layout.addLayout(progress)

        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAccessibleName("Batch targets")
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # Long folder paths are shortened in the middle so that the error stays readable.
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(3, 280)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setWordWrap(False)
        header.setStretchLastSection(True)
        header.setHighlightSections(False)
        self.table.itemActivated.connect(self._on_item_double_clicked)
        layout.addWidget(self.table, stretch=1)

        footer = QHBoxLayout()
        footer.addWidget(theme.label("Double-click a completed target to open its result.", "muted"))
        footer.addStretch()
        self.btn_more = QPushButton("Load more")
        self.btn_more.setEnabled(False)
        self.btn_more.clicked.connect(
            lambda: self.inspect_requested.emit(self.txt_job_id.text().strip(), self._loaded_offset))
        footer.addWidget(self.btn_more)
        layout.addLayout(footer)

        self._start_time: float | None = None
        self._target_rows: dict[str, int] = {}
        self._loaded_offset = 0

    def _load_job(self) -> None:
        job_id = self.txt_job_id.text().strip()
        if job_id:
            self.table.setRowCount(0)
            self._target_rows.clear()
            self._loaded_offset = 0
            self.btn_more.setEnabled(False)
            self.inspect_requested.emit(job_id, 0)

    def on_batch_snapshot(self, data: dict[str, Any]) -> None:
        """Restore a page of persisted targets, including errors and bundle paths."""
        if data.get("job_id") != self.txt_job_id.text().strip():
            return
        tasks = data.get("tasks", [])
        for task in tasks:
            self.on_batch_progress({**task, "total_targets": data["total_targets"],
                                    "completed_targets": data["completed_targets"],
                                    "failed_targets": data["failed_targets"]})
        self._loaded_offset = int(data.get("task_offset", 0)) + len(tasks)
        self.btn_more.setEnabled(self._loaded_offset < int(data["total_targets"]))
        if not tasks:
            self.lbl_stats.setText(f"Job {data.get('status', 'unknown')}: no targets in this page")

    def _browse_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a manifest or FITS file",
            "",
            "Manifest or FITS (*.json *.fits);;All Files (*)",
        )
        if path:
            self.txt_source.setText(path)

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a folder of light curves")
        if path:
            self.txt_source.setText(path)

    def _on_start_clicked(self) -> None:
        src = self.txt_source.text().strip()
        if not src:
            self.lbl_stats.setText("Choose a folder, manifest or FITS file first.")
            self.txt_source.setFocus()
            return
        dev = self.combo_device.currentText()
        workers = self.spin_workers.value()
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.prog_bar.setValue(0)
        self.table.setRowCount(0)
        self._target_rows.clear()
        self._start_time = time.perf_counter()
        self.lbl_stats.setText("Batch started; no target has finished yet.")
        self.start_batch_requested.emit(src, dev, workers)

    def on_batch_progress(self, data: dict[str, Any]) -> None:
        """Handle streaming progress from BatchProgress event."""
        task_id = str(data.get("task_id", ""))
        target_id = str(data.get("target_id", task_id.split(":")[-1]))
        status = str(data.get("status", ""))
        bundle = str(data.get("bundle_path", "") or "")
        err = str(data.get("error_message", "") or "")
        c_count = data.get("candidate_count", None)

        if target_id not in self._target_rows:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self._target_rows[target_id] = row
            self.table.setItem(row, 0, QTableWidgetItem(target_id))
        else:
            row = self._target_rows[target_id]

        status_item = QTableWidgetItem(status)
        if status in self.STATUS_COLORS:
            status_item.setForeground(QColor(self.STATUS_COLORS[status]))
        self.table.setItem(row, 1, status_item)
        self.table.setItem(row, 2, QTableWidgetItem(str(c_count) if c_count is not None else "—"))
        for column, text in ((3, bundle), (4, err)):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(row, column, item)

        # Update stats
        total = int(data.get("total_targets", 0))
        completed = int(data.get("completed_targets", 0))
        failed = int(data.get("failed_targets", 0))
        if total > 0:
            self.prog_bar.setValue(round(100 * (completed + failed) / total))

        rate = ""
        if self._start_time is not None and completed:
            rate = f", {completed / (time.perf_counter() - self._start_time):.2f} targets per second"
        self.lbl_stats.setText(f"{completed} completed, {failed} failed of {total}{rate}")

    def on_batch_finished(self) -> None:
        """Batch process completed or terminated."""
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _on_item_double_clicked(self, item: QTableWidgetItem) -> None:
        row = item.row()
        bundle_item = self.table.item(row, 3)
        if bundle_item and bundle_item.text():
            self.open_bundle_requested.emit(bundle_item.text())
