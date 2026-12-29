"""Main workstation window for TransitEye Desktop."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QPointF, QSize, Qt, QUrl
from PyQt6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from transiteye.domain.flag_notes import describe_flags
from transiteye_desktop import theme
from transiteye_desktop.bridge import BackendProcessBridge
from transiteye_desktop.bundle_loader import LoadedBundle, load_result_bundle
from transiteye_desktop.report_loader import (
    LoadedReport,
    load_report,
    smallest_planets,
    star_summary,
)
from transiteye_desktop.sample import resolve_sample
from transiteye_desktop.widgets.batch_panel import BatchPanel
from transiteye_desktop.widgets.candidate_table_widget import CandidateTableWidget
from transiteye_desktop.widgets.classification_card import ClassificationCard
from transiteye_desktop.widgets.folded_transit_widget import FoldedTransitWidget
from transiteye_desktop.widgets.light_curve_widget import LightCurvePlotWidget
from transiteye_desktop.widgets.periodogram_widget import PeriodogramWidget
from transiteye_desktop.widgets.vetting_card import VettingCard

HISTORICAL_MODEL = Path(".transiteye-workspace/models/morphology_real_catalog_v1")
HISTORICAL_CALIBRATOR_SHA256 = "59338074204c8545bad72711a82e45713a29f811ecd78cb3a59194c0d4a5c9a7"
HISTORICAL_MODEL_SHA256 = {
    "model_metadata.json": "aa930ff02dd56a0da22be50ef5386989f43615cd1c6f26524f4a3fd04bf093a3",
    "estimator.joblib": "de139441237410d11603737231f7bd842c6806b90c5d24f35e85319a57aca72b",
    "calibrator.joblib": HISTORICAL_CALIBRATOR_SHA256,
}


QWIDGETSIZE_MAX = 16777215
"""Qt's own value for no maximum size, which PyQt6 does not export."""

START_TEXT = (
    "TransitEye searches one star's brightness for repeating dips, fits each one, and shows the "
    "checks that separate a possible planet from an eclipsing star or a noisy measurement. "
    "A signal it finds is something to investigate, not a confirmed planet."
)


class StartPage(QWidget):
    """Empty state with a drawing of starlight that dims, in the style of the folded signal."""

    def __init__(self) -> None:
        super().__init__()
        theme.set_surface(self)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        super().paintEvent(event)
        width, height = self.width(), self.height()
        level, depth = 0.62 * height, 0.17 * height
        centre, half, ingress = 0.66 * width, 0.13 * width, 0.022 * width
        outline = QPainterPath(QPointF(0, height))
        outline.lineTo(0, level)
        outline.lineTo(centre - half, level)
        outline.lineTo(centre - half + ingress, level + 0.86 * depth)
        # The floor is rounded because a star's disc is brighter at its centre.
        outline.quadTo(centre, level + 1.14 * depth, centre + half - ingress, level + 0.86 * depth)
        outline.lineTo(centre + half, level)
        outline.lineTo(width, level)
        outline.lineTo(width, height)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        light = QLinearGradient(0, level, 0, height)
        light.setColorAt(0.0, QColor(theme.LIGHT_BODY))
        light.setColorAt(1.0, QColor(theme.PANEL))
        painter.fillPath(outline, light)
        painter.end()


class TransitEyeMainWindow(QMainWindow):
    """Scientific desktop analysis interface for TransitEye."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("TransitEye")
        # The screen's free area can be smaller than the preferred size on a scaled laptop display.
        screen = QGuiApplication.primaryScreen()
        size = QSize(1400, 900)
        self.resize(size.boundedTo(screen.availableSize() * 0.95) if screen else size)

        self._bridge = BackendProcessBridge(self)
        self._current_bundle: LoadedBundle | None = None
        self._current_fits: Path | None = None
        self._current_tpf: Path | None = None
        self._report: LoadedReport | None = None
        self._searching_tic: int | None = None
        self._selected_candidate_index: int = 0
        self._is_running = False
        self._signals_shown = True

        self._init_ui()
        self._show_input()
        self._connect_signals()

    def _init_ui(self) -> None:
        self._init_actions()
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.setCentralWidget(self.tabs)

        target = QWidget()
        layout = QVBoxLayout(target)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_start_page())
        self.pages.addWidget(self._build_result_page())
        layout.addWidget(self.pages, stretch=1)
        self.tabs.addTab(target, "Target")

        self.batch_panel = BatchPanel()
        self.tabs.addTab(self.batch_panel, "Batch")

        self.status_bar = self.statusBar()
        self.lbl_status = QLabel("Ready")
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setFixedSize(220, 8)
        self.prog_bar.setTextVisible(False)
        self.prog_bar.setVisible(False)
        self.lbl_sample = QLabel("Sample: real TESS data")
        self.lbl_sample.setVisible(False)
        self.status_bar.addWidget(self.lbl_status, stretch=1)
        self.status_bar.addPermanentWidget(self.lbl_sample)
        self.status_bar.addPermanentWidget(self.prog_bar)

    def _init_actions(self) -> None:
        """Create the menu bar, which holds every action and its shortcut."""

        def add(menu: QMenu, text: str, slot: Callable[[], None], shortcut: str = "") -> QAction:
            action = QAction(text, self)
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda _checked=False: slot())
            menu.addAction(action)
            return action

        menu_bar = self.menuBar()
        # A window-local menu bar behaves the same on every Linux desktop.
        menu_bar.setNativeMenuBar(False)
        file_menu = menu_bar.addMenu("&File")
        self.action_open_fits = add(file_menu, "Open light curve…", self._on_open_fits, "Ctrl+O")
        self.action_open_tpf = add(file_menu, "Add target pixel file…", self._on_open_tpf)
        self.action_load_bundle = add(file_menu, "Open saved result…", self._on_load_bundle_dialog)
        file_menu.addSeparator()
        self.action_open_session = add(file_menu, "Open session…", self._on_open_session_dialog)
        self.action_save_session = add(file_menu, "Save session…", self._on_save_session_dialog, "Ctrl+S")
        file_menu.addSeparator()
        self.action_open_report = add(file_menu, "Open full report", self._on_open_report, "Ctrl+Shift+R")
        self.action_export_sheet = add(
            file_menu, "Export vetting sheet…", self._on_export_vetting_sheet_dialog, "Ctrl+E")
        self.action_export_bundle = add(file_menu, "Export result files…", self._on_export_bundle)
        file_menu.addSeparator()
        self.action_quit = add(file_menu, "Quit", self.close, "Ctrl+Q")

        analysis_menu = menu_bar.addMenu("&Analysis")
        self.action_analyze = add(analysis_menu, "Analyze", self._on_analyze_clicked, "Ctrl+R")
        self.action_star = add(analysis_menu, "Search a star by TIC number…", self._on_search_star, "Ctrl+T")
        self.action_cancel = add(analysis_menu, "Cancel analysis", self._bridge.cancel)
        self.action_cancel.setEnabled(False)
        analysis_menu.addSeparator()
        self.action_sample = add(analysis_menu, "Analyze the sample star", self.start_sample, "Ctrl+Shift+D")

        help_menu = menu_bar.addMenu("&Help")
        self.action_graph_guide = add(help_menu, "Graph guide", self._on_graph_guide, "F1")

    def _build_header(self) -> QWidget:
        """Name the target on the left; hold the search settings and Analyze on the right."""
        header = QWidget()
        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        names = QVBoxLayout()
        names.setSpacing(2)
        self.lbl_target = theme.label("No light curve open", "title")
        self.lbl_input = theme.label("", "muted")
        # A long file name is cut off instead of pushing the search settings off the window.
        self.lbl_input.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        names.addWidget(self.lbl_target)
        names.addWidget(self.lbl_input)
        layout.addLayout(names, stretch=1)

        self.combo_section = QComboBox()
        self.combo_section.setAccessibleName("Sector shown")
        self.combo_section.setToolTip("The report holds one result for each sector of this star.")
        self.combo_section.activated.connect(self._on_section_chosen)
        layout.addWidget(self.combo_section)
        layout.addSpacing(10)

        self.spin_min_period = QDoubleSpinBox()
        self.spin_min_period.setRange(0.1, 500.0)
        self.spin_min_period.setDecimals(2)
        self.spin_min_period.setValue(0.3)
        self.spin_min_period.setAccessibleName("Shortest period in days")
        self.spin_min_period.setToolTip(
            "Shortest trial period. This also affects the current transit-duration grid.")
        self.spin_max_period = QDoubleSpinBox()
        self.spin_max_period.setRange(0.0, 500.0)
        self.spin_max_period.setDecimals(2)
        self.spin_max_period.setSpecialValueText("Automatic")
        self.spin_max_period.setAccessibleName("Longest period in days")
        self.spin_max_period.setToolTip(
            "Automatic searches up to half the observation baseline. Longer periods may have too few "
            "events to identify aliases reliably.")
        self.combo_device = QComboBox()
        self.combo_device.addItems(["auto", "cuda", "cpu"])
        self.combo_device.setAccessibleName("Compute device")
        self.check_historical_model = QCheckBox("Use historical morphology model (experimental)")
        self.check_historical_model.setToolTip(
            "Opt in to the local historical four-class model. Its performance and calibration "
            "have not been validated on the current pipeline."
        )

        settings = QVBoxLayout()
        settings.setSpacing(6)
        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        for widget in (
            theme.label("Search periods", "muted"), self.spin_min_period, theme.label("to", "muted"),
            self.spin_max_period, theme.label("days", "muted"),
        ):
            search_row.addWidget(widget)
        search_row.addSpacing(10)
        search_row.addWidget(theme.label("Device", "muted"))
        search_row.addWidget(self.combo_device)
        settings.addLayout(search_row)
        settings.addWidget(self.check_historical_model)
        layout.addLayout(settings)
        layout.addSpacing(10)

        self.btn_analyze = QPushButton("Analyze")
        self.btn_analyze.setProperty("role", "primary")
        self.btn_analyze.clicked.connect(self._on_analyze_clicked)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._bridge.cancel)
        for button in (self.btn_analyze, self.btn_cancel):
            button.setMinimumSize(104, 38)
            layout.addWidget(button)
        return header

    def _build_start_page(self) -> QWidget:
        """Offer the ways to begin while there is no result to show."""
        page = StartPage()
        column = QVBoxLayout(page)
        column.setContentsMargins(48, 72, 48, 40)
        column.setSpacing(10)

        self.lbl_start_title = theme.label("Open a TESS light curve to look for transits", "title")
        self.lbl_start_text = theme.label(START_TEXT, "muted", wrap=True)
        self.lbl_start_text.setFixedWidth(560)
        column.addWidget(self.lbl_start_title)
        column.addWidget(self.lbl_start_text)
        column.addSpacing(10)
        self.start_buttons = QWidget()
        buttons = QHBoxLayout(self.start_buttons)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(8)
        self.btn_open_fits = QPushButton("Open light curve…")
        self.btn_open_fits.setProperty("role", "primary")
        self.btn_open_fits.clicked.connect(self._on_open_fits)
        self.btn_load_bundle = QPushButton("Open saved result…")
        self.btn_load_bundle.clicked.connect(self._on_load_bundle_dialog)
        self.btn_sample = QPushButton("Analyze the sample star")
        self.btn_sample.clicked.connect(lambda: self.start_sample())
        self.btn_star = QPushButton("Search a star by TIC number…")
        self.btn_star.clicked.connect(self._on_search_star)
        for button in (self.btn_open_fits, self.btn_star, self.btn_load_bundle, self.btn_sample):
            buttons.addWidget(button)
        buttons.addStretch()
        column.addWidget(self.start_buttons)
        column.addStretch()
        return page

    def _build_result_page(self) -> QWidget:
        """Lay the evidence out in reading order: the data, the signals, then one signal closely."""
        self.lc_widget = LightCurvePlotWidget()
        self.candidate_table = CandidateTableWidget()
        self.folded_widget = FoldedTransitWidget()
        self.periodogram_widget = PeriodogramWidget()
        self.vetting_card = VettingCard()
        self.classification_card = ClassificationCard()

        self.signals_panel = signals = QWidget()
        theme.set_surface(signals)
        signals_layout = QVBoxLayout(signals)
        signals_layout.setContentsMargins(0, 8, 0, 0)
        signals_layout.setSpacing(4)
        self.lbl_search_summary = theme.label("", "muted", wrap=True)
        heading = QHBoxLayout()
        heading.setContentsMargins(12, 0, 12, 0)
        heading.setSpacing(16)
        heading.addWidget(theme.label("Signals found", "heading"))
        heading.addWidget(self.lbl_search_summary, stretch=1)
        signals_layout.addLayout(heading)
        signals_layout.addWidget(self.candidate_table, stretch=1)
        signals_layout.addStretch(0)

        evidence_body = QWidget()
        evidence_body.setObjectName("scrollBody")
        evidence = QVBoxLayout(evidence_body)
        evidence.setContentsMargins(14, 10, 14, 14)
        evidence.setSpacing(16)
        cautions = QVBoxLayout()
        cautions.setSpacing(6)
        cautions.addWidget(theme.label("Before you trust this signal", "heading"))
        self.lbl_candidate_details = theme.label("", wrap=True)
        cautions.addWidget(self.lbl_candidate_details)
        evidence.addLayout(cautions)
        evidence.addWidget(self.vetting_card)
        evidence.addWidget(self.classification_card)
        evidence.addStretch()
        self.evidence_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(evidence_body)

        closer = QSplitter(Qt.Orientation.Horizontal)
        for widget, minimum in ((self.folded_widget, 340), (self.periodogram_widget, 300), (scroll, 340)):
            widget.setMinimumWidth(minimum)
            closer.addWidget(widget)
        closer.setSizes([560, 440, 400])

        self.result_splitter = page = QSplitter(Qt.Orientation.Vertical)
        for widget, minimum in ((self.lc_widget, 160), (signals, 136), (closer, 230)):
            widget.setMinimumHeight(minimum)
            page.addWidget(widget)
        page.setSizes([240, 172, 410])
        page.setStretchFactor(0, 2)
        page.setStretchFactor(1, 0)
        page.setStretchFactor(2, 3)
        for splitter in (page, closer):
            splitter.setHandleWidth(6)
            splitter.setChildrenCollapsible(False)
        return page

    def select_input(self, fits_path: Path, tpf_path: Path | None = None) -> None:
        """Make a light curve the next input without starting an analysis."""
        self._current_fits = Path(fits_path)
        self._current_tpf = tpf_path
        self._show_input()
        self.lbl_status.setText(f"Selected: {self._current_fits.name}")

    def _show_input(self) -> None:
        """Keep the header and start page in step with the chosen input and shown result."""
        bundle = self._current_bundle
        parts = []
        if self._current_fits:
            parts.append(f"Input: {self._current_fits.name}")
        if self._current_tpf:
            parts.append(f"with pixel file {self._current_tpf.name}")
        if bundle:
            sector = (bundle.metadata.get("provenance") or {}).get("sector")
            self.lbl_target.setText(
                f"TIC {bundle.target_id}" + (f", sector {sector}" if sector is not None else ""))
            if not parts:
                parts.append(f"Saved result: {bundle.bundle_path.name}")
        elif self._searching_tic is not None and self._is_running:
            self.lbl_target.setText(f"Searching TIC {self._searching_tic}")
            self.lbl_start_title.setText("Searching every sector of this star")
            self.lbl_start_text.setText(
                "The light curves are downloaded from the MAST archive, searched one by one, and then all "
                "together. A star with many sectors can take an hour or more. The current step is shown at "
                "the bottom of the window.")
        elif self._current_fits and self._is_running and not self._bridge.batch_job_id:
            self.lbl_target.setText("Analyzing")
            self.lbl_start_title.setText("Searching for transits")
            self.lbl_start_text.setText(
                f"{self._current_fits.name}\n\nThe result opens here when the analysis finishes. "
                "The current step is shown at the bottom of the window.")
        elif self._current_fits:
            self.lbl_target.setText("Ready to analyze")
            self.lbl_start_title.setText("Light curve selected")
            self.lbl_start_text.setText(
                f"{self._current_fits.name}\n\nCheck the search periods above, then choose Analyze.")
        else:
            self.lbl_target.setText("No light curve open")
            self.lbl_start_title.setText("Open a TESS light curve to look for transits")
            self.lbl_start_text.setText(START_TEXT)
        self.lbl_input.setText(" ".join(parts))
        self.lbl_input.setToolTip(" ".join(parts))
        self.pages.setCurrentIndex(1 if bundle else 0)
        self._update_buttons()

    def _update_buttons(self) -> None:
        """Offer Analyze only with an input, and swap it for Cancel during a run."""
        running = self._is_running
        ready = self._current_fits is not None and not running
        self.btn_analyze.setEnabled(ready)
        self.action_analyze.setEnabled(ready)
        self.btn_analyze.setVisible(not running)
        self.btn_cancel.setVisible(running)
        self.start_buttons.setVisible(not running or bool(self._bridge.batch_job_id))
        has_result = self._current_bundle is not None
        self.action_star.setEnabled(not running)
        self.action_open_report.setEnabled(self._report is not None)
        sections = self._report.sections if self._report else []
        self.combo_section.setVisible(len(sections) > 1)
        self.action_export_sheet.setEnabled(has_result)
        self.action_export_bundle.setEnabled(has_result)

    def _connect_signals(self) -> None:
        # Bridge signals
        self._bridge.progress_changed.connect(self._on_progress_changed)
        self._bridge.batch_progress.connect(self.batch_panel.on_batch_progress)
        self._bridge.batch_snapshot.connect(self.batch_panel.on_batch_snapshot)
        self._bridge.export_completed.connect(
            lambda path: self.lbl_status.setText(f"Exported vetting sheet: {Path(path).name}")
        )
        self._bridge.export_failed.connect(
            lambda error: QMessageBox.warning(self, "Export Failed", error)
        )
        self._bridge.analysis_completed.connect(self._on_analysis_completed)
        self._bridge.preview_ready.connect(self._on_preview_ready)
        self._bridge.analysis_failed.connect(self._on_analysis_failed)
        self._bridge.process_state_changed.connect(self._on_process_state_changed)

        # Batch panel signals
        self.batch_panel.start_batch_requested.connect(self._on_start_batch)
        self.batch_panel.cancel_batch_requested.connect(self._bridge.cancel)
        self.batch_panel.control_requested.connect(self._on_batch_control)
        self.batch_panel.resume_requested.connect(self._on_resume_batch)
        self.batch_panel.inspect_requested.connect(self._bridge.inspect_batch)
        self.batch_panel.open_bundle_requested.connect(self._on_open_batch_bundle)

        # Candidate table selection
        self.candidate_table.candidate_selected.connect(self._on_candidate_selected)

        # Interactive periodogram peak picking
        self.periodogram_widget.period_selected.connect(self._on_period_picked)

    def _on_period_picked(self, period: float) -> None:
        """Handle user clicking an alternative period peak on the periodogram."""
        if not self._current_bundle or not self._current_bundle.candidates:
            return
        if self._selected_candidate_index >= len(self._current_bundle.candidates):
            return
        from dataclasses import replace

        cand = self._current_bundle.candidates[self._selected_candidate_index]
        custom_cand = replace(
            cand, period_days=period, trapezoid_model_curve=None, batman_model_curve=None,
        )
        self.folded_widget.set_candidate(
            custom_cand,
            self._current_bundle.times,
            self._current_bundle.detrended_flux,
        )
        self.lbl_status.setText(f"Preview folded at {period:.5f} days; no fit was performed.")

    def _on_graph_guide(self) -> None:
        """Explain the plots without changing or interpreting scientific results."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Graph guide")
        dialog.resize(680, 560)
        layout = QVBoxLayout(dialog)
        text = QTextBrowser(dialog)
        text.setOpenExternalLinks(False)
        text.setHtml("""
        <h2>Reading the TransitEye graphs</h2>
        <p>Select a candidate in the table to see its folded profile and fit. A candidate is a
        signal to investigate, not confirmation of a planet.</p>
        <h3>Brightness and trend</h3>
        <p>The pale line shows the input PDCSAP or SAP flux; violet shows the estimated slow trend, and
        pink dots mark data flagged as unreliable.
        The time axis uses BJD − 2457000 days. The line breaks where there are no observations.</p>
        <h3>Flat brightness (trend removed)</h3>
        <p>The lower plot shows normalized brightness after trend removal; 1 is the approximate baseline.
        Blue windows mark predicted events for the selected candidate. Gaps and noise can make
        apparent dips misleading.</p>
        <h3>Box Least-Squares (BLS)</h3>
        <p>Peaks show periods at which a repeating box-shaped dip fits the data. Blue marks the
        selected period; dashed violet marks half and twice that period. Power is not a planet probability.
        The period axis is logarithmic.</p>
        <h3>Lomb–Scargle</h3>
        <p>Peaks indicate approximately sinusoidal periodic variability, which may have several
        causes. The period axis is logarithmic; long periods and gaps require caution.</p>
        <h3>Phase-folded profile</h3>
        <p>Observations are aligned at the selected period. Smaller points are observations and
        larger points are binned medians. Blue is the trapezoid fit; dashed violet is the optional
        physical fit. The filled area shows the binned light, so a dip appears as missing light. A dip around zero can indicate a repeating signal, but aliases remain possible.</p>
        <h3>Fit residuals</h3>
        <p>Observed brightness minus the available fitted model; the physical model is used when
        present, otherwise the trapezoid. Patterns around zero can show a poor fit. A good-looking
        fit does not establish the signal's cause.</p>
        <p>Clicking a periodogram previews a different folded period; it does not perform a new fit.</p>
        """)
        layout.addWidget(text)
        dialog.exec()

    def _on_open_fits(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open TESS Light Curve FITS",
            "",
            "FITS Files (*.fits *.fits.gz);;All Files (*)",
        )
        if path:
            if not self.lbl_sample.isHidden():
                self.check_historical_model.setChecked(False)
            self.lbl_sample.setVisible(False)
            self._clear_result("This light curve has not been analyzed yet.")
            self.select_input(Path(path))

    def start_sample(self, path: Path | None = None) -> None:
        """Run an actual FITS input through the ordinary analysis process."""
        if self._bridge.is_running:
            self.lbl_status.setText("Another analysis is already running.")
            return
        try:
            sample = resolve_sample(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Sample Unavailable", str(error))
            return

        if self._model_options() is None:
            return

        self._current_fits = sample
        self._current_tpf = None
        self.combo_device.setCurrentText("cpu")
        self.spin_min_period.setValue(0.3)
        self.spin_max_period.setValue(0.0)
        self._clear_result("Analyzing sample light curve.")
        self.lbl_sample.setVisible(True)
        self.tabs.setCurrentIndex(0)
        self._on_analyze_clicked()

    def _clear_result(self, message: str) -> None:
        self._current_bundle = None
        self._report = None
        self._selected_candidate_index = 0
        self.lc_widget.clear()
        self.periodogram_widget.clear()
        self.candidate_table.clear()
        self.folded_widget.clear()
        self.classification_card.clear()
        self.classification_card.set_model_note(None)
        self.vetting_card.clear()
        self.lbl_candidate_details.clear()
        self.lbl_search_summary.setText(message)
        self._show_input()

    def _on_open_tpf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open TESS Companion Target Pixel File (TPF)",
            "",
            "TPF FITS Files (*_tp.fits *.fits);;All Files (*)",
        )
        if path:
            self._current_tpf = Path(path)
            self._show_input()
            self.lbl_status.setText(f"Selected pixel file: {self._current_tpf.name}")

    def _on_analyze_clicked(self) -> None:
        if self._bridge.is_running:
            self.lbl_status.setText("Another analysis is already running.")
            return
        if not self._current_fits or not self._current_fits.exists():
            QMessageBox.warning(
                self, "No Input File", "Please select a valid TESS FITS file first."
            )
            return

        dev = self.combo_device.currentText()
        minimum = self.spin_min_period.value()
        maximum = self.spin_max_period.value() or None
        if maximum is not None and maximum <= minimum:
            QMessageBox.warning(self, "Invalid Search Range", "The maximum period must exceed the minimum period.")
            return
        model_options = self._model_options()
        if model_options is None:
            return
        self._bridge.analyze_fits(
            self._current_fits,
            device=dev,
            tpf_path=self._current_tpf,
            min_period_days=minimum,
            max_period_days=maximum,
            **model_options,
        )

    def _on_search_star(self) -> None:
        """Ask for a TIC number and search all of the star's sectors."""
        text, accepted = QInputDialog.getText(
            self, "Search a star", "TIC number, for example 307210830. Needs an internet connection.")
        if not accepted:
            return
        digits = text.upper().replace("TIC", "").strip()
        if not digits.isdecimal():
            QMessageBox.warning(self, "Not a TIC Number", f"“{text}” is not a TIC number.")
            return
        self.search_star(int(digits))

    def search_star(self, tic: int) -> None:
        """Search every sector of one star, and all sectors together."""
        if self._bridge.is_running:
            self.lbl_status.setText("Another analysis is already running.")
            return
        minimum = self.spin_min_period.value()
        maximum = self.spin_max_period.value() or None
        if maximum is not None and maximum <= minimum:
            QMessageBox.warning(self, "Invalid Search Range", "The maximum period must exceed the minimum period.")
            return
        options = self._model_options()
        if options is None:
            return
        self._current_fits = self._current_tpf = None
        self._searching_tic = tic
        self.lbl_sample.setVisible(False)
        self._clear_result(f"Searching TIC {tic}.")
        self._bridge.analyze_fits(None, tic=tic, device=self.combo_device.currentText(),
                                  min_period_days=minimum, max_period_days=maximum, **options)

    def _on_section_chosen(self, index: int) -> None:
        if self._report and index != self._report.index:
            self.display_bundle_from_path(self._report.sections[index][1])

    def _on_open_report(self) -> None:
        """Show the report page in the default browser."""
        if self._report and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._report.html_path))):
            QMessageBox.information(self, "Full Report", f"The report is saved at:\n{self._report.html_path}")

    def _on_preview_ready(self, bundle_path: str) -> None:
        """Show the signals of the first light curve while their error bars are measured."""
        if self._current_bundle is None:
            self.vetting_card.report_pending = True
            self.display_bundle_from_path(bundle_path)
            self.lbl_status.setText("Measuring error bars and checks. This can take a few minutes.")

    def _model_options(self) -> dict[str, Any] | None:
        if not self.check_historical_model.isChecked():
            return {}
        model_dir = HISTORICAL_MODEL.resolve()
        if not all((model_dir / name).is_file() for name in HISTORICAL_MODEL_SHA256):
            QMessageBox.warning(
                self, "Classifier Unavailable",
                f"The historical classifier bundle is missing from {model_dir}. "
                "Uncheck the model option to analyze without classification.",
            )
            return None
        try:
            for name, expected in HISTORICAL_MODEL_SHA256.items():
                with (model_dir / name).open("rb") as source:
                    actual = hashlib.file_digest(source, "sha256").hexdigest()
                if actual != expected:
                    raise ValueError(f"Checksum mismatch for {name}.")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Classifier Unavailable", str(error))
            return None
        return {"model_dir": model_dir, "model_calibrator_sha256": HISTORICAL_CALIBRATOR_SHA256}

    def _on_start_batch(self, source: str, device: str, workers: int) -> None:
        if self._bridge.is_running:
            self.batch_panel.on_batch_finished()
            self.batch_panel.btn_start.setEnabled(False)
            self.lbl_status.setText("Another analysis is already running.")
            return
        minimum = self.spin_min_period.value()
        maximum = self.spin_max_period.value() or None
        if maximum is not None and maximum <= minimum:
            self.batch_panel.on_batch_finished()
            QMessageBox.warning(self, "Invalid Search Range", "The maximum period must exceed the minimum period.")
            return
        model_options = self._model_options()
        if model_options is None:
            self.batch_panel.on_batch_finished()
            return
        self._bridge.run_batch(
            source_path=source,
            device=device,
            workers=workers,
            min_period_days=minimum,
            max_period_days=maximum,
            **model_options,
        )
        self.lbl_sample.setVisible(False)
        self.batch_panel.txt_job_id.setText(self._bridge.batch_job_id or "")

    def _on_batch_control(self, action: str, job_id: str) -> None:
        if job_id:
            self._bridge.control_batch(action, job_id)

    def _on_resume_batch(self, job_id: str, workers: int) -> None:
        if job_id and not self._bridge.is_running:
            self.lbl_sample.setVisible(False)
            self._bridge.resume_batch(job_id, workers)

    def _on_open_batch_bundle(self, path: str) -> None:
        self.display_bundle_from_path(path)
        self.lbl_sample.setVisible(False)

    def _on_progress_changed(self, stage: str, fraction: float) -> None:
        self.lbl_status.setText(stage.replace("_", " ").capitalize() if "_" in stage else stage)
        if 0 < fraction < 1:
            self.prog_bar.setVisible(True)
            self.prog_bar.setValue(int(round(fraction * 100)))
        else:
            self.prog_bar.setVisible(False)

    def _on_process_state_changed(self, is_running: bool) -> None:
        self.btn_cancel.setEnabled(is_running)
        self.action_sample.setEnabled(not is_running)
        self.btn_sample.setEnabled(not is_running)
        self.action_cancel.setEnabled(is_running)
        self._is_running = is_running
        if not is_running:
            self._searching_tic = None
            self.vetting_card.report_pending = False
        self._show_input()
        self.batch_panel.btn_start.setEnabled(not is_running)
        if not is_running:
            self.prog_bar.setVisible(False)
            self.batch_panel.on_batch_finished()

    def _on_analysis_completed(self, bundle_path: str, summary: dict) -> None:
        if "job_id" in summary:
            self.lbl_status.setText(
                f"Batch {summary.get('status', 'finished')}: "
                f"{summary.get('completed_targets', 0)} completed, {summary.get('failed_targets', 0)} failed."
            )
        else:
            self.lbl_status.setText("Analysis completed successfully.")
        if bundle_path:
            self.display_bundle_from_path(bundle_path)

    def _on_analysis_failed(self, error_msg: str) -> None:
        self.lbl_status.setText(f"Error: {error_msg}")
        QMessageBox.critical(
            self, "Analysis Failed", f"Backend execution error:\n\n{error_msg}"
        )

    def display_bundle_from_path(self, bundle_dir: str | Path, *, raise_on_error: bool = False) -> None:
        """Load and render bundle in the inspector tab."""
        try:
            bundle = load_result_bundle(bundle_dir)
        except Exception as e:
            if raise_on_error:
                raise ValueError(f"Could not load the saved result bundle {bundle_dir}: {e}") from e
            QMessageBox.warning(self, "Failed to Load Bundle", str(e))
            return

        self._current_bundle = bundle
        self._report = report = load_report(bundle.bundle_path)
        self.combo_section.clear()
        if report:
            self.combo_section.addItems([name for name, _ in report.sections])
            self.combo_section.setCurrentIndex(report.index)
        self._drop_unrelated_input(bundle)
        self.classification_card.set_model_note(bundle.metadata.get("model_id"))
        self.tabs.setCurrentIndex(0)  # switch to Inspector

        # Populate plots and tables
        self.lc_widget.set_bundle(bundle)
        self.periodogram_widget.set_bundle(bundle)
        self.candidate_table.set_candidates(bundle.candidates, report)
        if len(bundle.bls_periods):
            period_range = f"{min(bundle.bls_periods):.2f}–{max(bundle.bls_periods):.2f} days"
            if bundle.status == "no_significant_signal":
                self.lbl_search_summary.setText(
                    f"No candidate exceeded the detection threshold. Searched periods: {period_range}. "
                    "Signals outside this range were not tested."
                )
            else:
                self.lbl_search_summary.setText(f"Searched periods: {period_range}.")
        else:
            self.lbl_search_summary.setText(f"Search status: {bundle.status.replace('_', ' ')}.")

        if report:
            self.lbl_search_summary.setText(" ".join(part for part in (
                self.lbl_search_summary.text(), smallest_planets(report.section),
                star_summary(report)) if part))

        # Without a signal there is nothing to fold or check, so the period search takes the space.
        for widget in (self.folded_widget, self.evidence_scroll, self.candidate_table):
            widget.setVisible(bool(bundle.candidates))
        self.signals_panel.setMinimumHeight(136 if bundle.candidates else 40)
        self.signals_panel.setMaximumHeight(QWIDGETSIZE_MAX if bundle.candidates else 64)
        if self._signals_shown != bool(bundle.candidates):
            # Only a change between the two layouts resets the heights the user may have dragged.
            self._signals_shown = bool(bundle.candidates)
            self.result_splitter.setSizes([240, 172, 410] if bundle.candidates else [330, 40, 452])
        if bundle.candidates:
            self._on_candidate_selected(0)
        else:
            self._selected_candidate_index = 0
            self.lbl_candidate_details.setText("There is no signal to check in this result.")
            self.folded_widget.clear()
            self.classification_card.clear()
            self.vetting_card.clear()
        self._show_input()

        failed_count = sum("fit_failed" in candidate.flags for candidate in bundle.candidates)
        self.lbl_status.setText(
            f"Loaded TIC {bundle.target_id}: {len(bundle.candidates)} signals, "
            f"{failed_count} failed fits"
        )

    def _drop_unrelated_input(self, bundle: LoadedBundle) -> None:
        """Clear the chosen input when the result records a different source file.

        Otherwise Analyze would run on one star, and a session would be saved for it, while the
        window shows another star's result.
        """
        source = (bundle.metadata.get("provenance") or {}).get("source_path")
        if source and self._current_fits and self._current_fits.resolve() != Path(source).resolve():
            self._current_fits = None
            self._current_tpf = None

    def _on_candidate_selected(self, index: int) -> None:
        if not self._current_bundle or index >= len(self._current_bundle.candidates):
            return

        self._selected_candidate_index = index
        cand = self._current_bundle.candidates[index]
        notes = describe_flags(cand.flags)
        notes.append("A repeating dip is not proof of a planet.")
        if cand.aliases_days:
            aliases = ", ".join(f"{value:.4f} d" for value in cand.aliases_days)
            notes.append(f"Aliases: these periods could also explain it: {aliases}.")
        self.lbl_candidate_details.setText("\n".join(notes))
        if "fit_failed" in cand.flags:
            errors = self._current_bundle.metadata.get("candidate_errors") or {}
            detail = errors.get(cand.candidate_id, "fit failed")
            self.lbl_status.setText(f"Fit failed; detector estimates are preliminary: {detail}")
        else:
            self.lbl_status.setText(
                f"Showing signal {index + 1} of {len(self._current_bundle.candidates)}")
        self.folded_widget.set_candidate(
            candidate=cand,
            times=self._current_bundle.times,
            detrended_flux=self._current_bundle.detrended_flux,
        )
        self.periodogram_widget.set_peak_period(cand.period_days)
        self.classification_card.set_candidate(cand)
        self.vetting_card.set_data(self._current_bundle, cand, self._report)

        if len(self._current_bundle.times) > 0:
            self.lc_widget.highlight_candidate_transits(
                period=cand.period_days,
                epoch=cand.epoch_days,
                duration_hours=cand.duration_hours,
                t_min=float(self._current_bundle.times[0]),
                t_max=float(self._current_bundle.times[-1]),
            )

    def _on_load_bundle_dialog(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(self, "Select Result Bundle Directory")
        if dir_path:
            self.display_bundle_from_path(dir_path)
            self.lbl_sample.setVisible(False)

    def save_session(self, session_file: str | Path) -> Path:
        """Persist current desktop workspace session to a .teye.json file."""
        dest = Path(session_file).expanduser().resolve()
        if not dest.name.endswith(".teye.json") and dest.suffix != ".json":
            dest = dest.with_suffix(".teye.json")
        dest.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "schema_version": "1",
            "fits_path": str(self._current_fits) if self._current_fits else None,
            "tpf_path": str(self._current_tpf) if self._current_tpf else None,
            "device": self.combo_device.currentText(),
            "search_min_period_days": self.spin_min_period.value(),
            "search_max_period_days": self.spin_max_period.value() or None,
            "bundle_path": str(self._current_bundle.bundle_path)
            if self._current_bundle
            else None,
            "selected_candidate_index": self._selected_candidate_index,
        }
        dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.lbl_status.setText(f"Saved session: {dest}")
        return dest

    def load_session(self, session_file: str | Path) -> None:
        """Restore desktop workspace session from a .teye.json file."""
        src = Path(session_file).expanduser().resolve()
        doc = json.loads(src.read_text(encoding="utf-8"))
        bundle_p = doc.get("bundle_path")
        if bundle_p and not Path(bundle_p).is_dir():
            raise FileNotFoundError(f"The result bundle saved in this session was not found: {bundle_p}")

        self.check_historical_model.setChecked(False)
        self.lbl_sample.setVisible(False)

        dev = str(doc.get("device", "auto"))
        idx = self.combo_device.findText(dev)
        if idx >= 0:
            self.combo_device.setCurrentIndex(idx)
        self.spin_min_period.setValue(float(doc.get("search_min_period_days", 0.3)))
        self.spin_max_period.setValue(float(doc.get("search_max_period_days") or 0.0))

        fits_p = doc.get("fits_path")
        self._current_fits = Path(fits_p) if fits_p else None
        tpf_p = doc.get("tpf_path")
        self._current_tpf = Path(tpf_p) if tpf_p else None

        if bundle_p and Path(bundle_p).is_dir():
            self.display_bundle_from_path(bundle_p, raise_on_error=True)
            cand_idx = int(doc.get("selected_candidate_index", 0))
            if (
                self._current_bundle
                and 0 <= cand_idx < len(self._current_bundle.candidates)
            ):
                self.candidate_table.table.selectRow(cand_idx)
                self._on_candidate_selected(cand_idx)
            self.lbl_status.setText(f"Loaded session: {src.name}")
        else:
            self._clear_result("This session has no saved analysis result.")
            self.lbl_status.setText(f"Loaded session without a result: {src.name}")

    def _on_save_session_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save TransitEye Session",
            "workspace.teye.json",
            "TransitEye Session (*.teye.json *.json)",
        )
        if path:
            try:
                saved = self.save_session(path)
                QMessageBox.information(self, "Session Saved", f"Session saved to:\n{saved}")
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Failed to Save Session", str(error))

    def _on_open_session_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open TransitEye Session",
            "",
            "TransitEye Session (*.teye.json *.json);;All Files (*)",
        )
        if path:
            try:
                self.load_session(path)
            except Exception as e:
                QMessageBox.warning(self, "Failed to Load Session", str(e))

    def export_vetting_sheet(self, output_file: str | Path) -> bool:
        """Export publication-grade PNG/PDF/SVG vetting summary sheet via backend CLI."""
        if not self._current_bundle:
            return False
        ok = self._bridge.export_vetting_sheet(
            self._current_bundle.bundle_path,
            output_file,
            candidate_index=self._selected_candidate_index,
        )
        if ok:
            self.lbl_status.setText(f"Exported vetting sheet: {Path(output_file).name}")
        return ok

    def _on_export_vetting_sheet_dialog(self) -> None:
        if not self._current_bundle:
            QMessageBox.information(
                self, "Export Vetting Sheet", "No active result bundle loaded to export."
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Diagnostic Vetting Sheet",
            f"vetting_{self._current_bundle.target_id}.pdf",
            "Figures (*.pdf *.png *.svg)",
        )
        if path:
            self.lbl_status.setText(f"Exporting vetting sheet: {Path(path).name}")
            self._bridge.start_vetting_sheet_export(
                self._current_bundle.bundle_path, path, self._selected_candidate_index,
            )

    def _on_export_bundle(self) -> None:
        if not self._current_bundle:
            QMessageBox.information(
                self, "Export", "No active result bundle loaded to export."
            )
            return

        out_dir = QFileDialog.getExistingDirectory(
            self, "Export Bundle Destination Directory"
        )
        if out_dir:
            dest = Path(out_dir) / self._current_bundle.bundle_path.name
            shutil.copytree(self._current_bundle.bundle_path, dest, dirs_exist_ok=True)
            QMessageBox.information(
                self, "Export Complete", f"Bundle exported to:\n{dest}"
            )
