"""Candidate rankings and attributes table widget."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from transiteye_desktop import theme
from transiteye_desktop.bundle_loader import LoadedCandidate
from transiteye_desktop.report_loader import SHORT_VERDICTS, LoadedReport

CLASS_NAMES = {
    "transit_like": "Transit-like",
    "eclipse_like": "Eclipse-like",
    "stellar_variability": "Stellar variability",
    "other_artifact": "Other artifact",
}
SOURCE_NAMES = {
    "target_consistent": "Consistent with target",
    "blend_suspected": "Blend suspected",
    "unresolved": "Unresolved",
    "not_assessed": "Not assessed",
}
SOURCE_COLORS = {
    "target_consistent": theme.GOOD,
    "blend_suspected": theme.BAD,
    "unresolved": theme.CAUTION,
}
VERDICT_COLORS = {
    "candidate": theme.GOOD,
    "likely_false_positive": theme.BAD,
    "insufficient_vetting": theme.CAUTION,
}


def _number(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


class CandidateTableWidget(QWidget):
    """Table widget presenting ranked transit candidates with classification and vetting."""

    candidate_selected = pyqtSignal(int)  # candidate index

    HEADERS = [
        "Rank",
        "Signal",
        "Verdict",
        "Period (days)",
        "Mid-event (BJD − 2457000)",
        "Depth (ppm)",
        "Undiluted (ppm)",
        "Duration (hours)",
        "Events seen",
        "SNR (white / red)",
        "Significance",
        "Shape class",
        "Class confidence",
        "Source position",
    ]
    OPTIONAL_COLUMNS = (2, 6, 10, 11, 12)
    TOOLTIPS = {
        2: "The verdict of the full report. The reasons are under Checks.",
        6: "Depth after correcting for light from neighbouring stars in the aperture.",
        9: "Detection signal-to-noise against independent noise, then against correlated noise.",
        10: "Search-wide significance. Empty unless a calibration was supplied for the run.",
        11: "Only filled when the experimental shape classifier was used.",
        13: "Whether the dip comes from the target star, as judged by the analysis.",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        for column, tip in self.TOOLTIPS.items():
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAccessibleName("Signals found")
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        header.setHighlightSections(False)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)

        layout.addWidget(self.table)
        self._candidates: list[LoadedCandidate] = []

    def set_candidates(self, candidates: list[LoadedCandidate],
                       report: LoadedReport | None = None) -> None:
        """Populate table with detected candidates, and the report's verdict where there is one."""
        self._candidates = candidates
        self.table.setRowCount(len(candidates))

        for row, c in enumerate(candidates):
            shape = "—"
            if c.probabilities:
                shape = CLASS_NAMES.get(c.predicted_class, c.predicted_class)
                if c.abstained:
                    shape += " (uncertain)"
            entry = report.entry(c.candidate_id) if report else None
            status = (entry or {}).get("vetting", {}).get("status")
            texts = [
                str(row + 1),
                f"{c.candidate_id} (fit failed)" if "fit_failed" in c.flags else c.candidate_id,
                "Repeat" if entry and entry.get("duplicate_of") else SHORT_VERDICTS.get(status, "—"),
                f"{c.period_days:.4f}",
                f"{c.epoch_days:.4f}",
                f"{c.depth_ppm:.1f}",
                _number(c.dilution_corrected_depth_ppm, ".1f"),
                f"{c.duration_hours:.2f}",
                str(c.observed_event_count),
                f"{c.detection_snr:.1f} / {_number(c.red_noise_snr, '.1f')}",
                _number(c.search_significance, ".3f"),
                shape,
                "—" if c.calibrated_confidence is None else f"{c.calibrated_confidence * 100.0:.1f}%",
                SOURCE_NAMES.get(c.source_assessment, c.source_assessment.replace("_", " ")),
            ]
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                side = Qt.AlignmentFlag.AlignRight if 3 <= col <= 10 or col == 12 else Qt.AlignmentFlag.AlignLeft
                item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
                self.table.horizontalHeaderItem(col).setTextAlignment(
                    side | Qt.AlignmentFlag.AlignVCenter)
            self.table.item(row, 2).setForeground(QColor(VERDICT_COLORS.get(status, theme.MUTED)))
            self.table.item(row, 13).setForeground(
                QColor(SOURCE_COLORS.get(c.source_assessment, theme.MUTED)))

        # Columns that no signal fills would only push the measured ones out of view.
        for col in self.OPTIONAL_COLUMNS:
            self.table.setColumnHidden(col, all(
                self.table.item(row, col).text() == "—" for row in range(len(candidates))))

        if len(candidates) > 0:
            self.table.selectRow(0)
            self.table.horizontalScrollBar().setValue(0)

    def _on_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.candidate_selected.emit(rows[0].row())

    def clear(self) -> None:
        """Clear candidate rows."""
        self._candidates.clear()
        self.table.setRowCount(0)
