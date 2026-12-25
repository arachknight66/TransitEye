"""Experimental shape-class summary and class probabilities."""

from __future__ import annotations

from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QProgressBar, QVBoxLayout, QWidget

from transiteye_desktop import theme
from transiteye_desktop.bundle_loader import LoadedCandidate
from transiteye_desktop.widgets.candidate_table_widget import CLASS_NAMES


class ClassificationCard(QWidget):
    """Shows the shape class, abstention status, and calibrated probabilities."""

    CLASSES = tuple(CLASS_NAMES)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(theme.label("Shape classifier (experimental)", "heading"))

        self.lbl_model_note = theme.label("", "muted", wrap=True)
        layout.addWidget(self.lbl_model_note)

        result = QHBoxLayout()
        self.lbl_badge = theme.label("Not classified")
        self.lbl_conf = theme.label("")
        result.addWidget(self.lbl_badge)
        result.addStretch()
        result.addWidget(self.lbl_conf)
        layout.addLayout(result)

        self.lbl_abstain = theme.label(
            "The classifier abstained: the shape is ambiguous or its confidence margin is too small.",
            wrap=True)
        self.lbl_abstain.setProperty("tone", "caution")
        layout.addWidget(self.lbl_abstain)

        self.bar_box = QWidget()
        grid = QGridLayout(self.bar_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.bars: dict[str, tuple[QWidget, QProgressBar]] = {}
        for row, name in enumerate(self.CLASSES):
            title = theme.label(CLASS_NAMES[name], "muted")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setFixedHeight(16)
            bar.setAccessibleName(f"{CLASS_NAMES[name]} probability")
            grid.addWidget(title, row, 0)
            grid.addWidget(bar, row, 1)
            self.bars[name] = (title, bar)
        layout.addWidget(self.bar_box)
        self.set_model_note(None)
        self.clear()

    def set_model_note(self, model_id: str | None) -> None:
        """Show the provenance limitation without changing the classification."""
        if model_id:
            self.lbl_model_note.setText(
                f"Model: {model_id}. Performance and calibration on the current pipeline are unverified."
            )
        else:
            self.lbl_model_note.setText("No classifier was used for this result.")

    def set_candidate(self, candidate: LoadedCandidate | None) -> None:
        """Update card for selected candidate."""
        self.clear()
        if candidate is None or not candidate.probabilities or candidate.calibrated_confidence is None:
            return

        name = candidate.predicted_class
        self.lbl_badge.setText(CLASS_NAMES.get(name, name))
        self.lbl_conf.setText(f"{candidate.calibrated_confidence * 100.0:.1f}%")
        self.lbl_abstain.setVisible(candidate.abstained)
        for class_name, (_, bar) in self.bars.items():
            bar.setFormat("%p%")
            bar.setValue(int(round(float(candidate.probabilities.get(class_name, 0.0)) * 100.0)))
        self._show_result(True)

    def clear(self) -> None:
        """Reset card to empty state."""
        self.lbl_badge.setText("Not classified")
        self.lbl_conf.setText("")
        self.lbl_abstain.setVisible(False)
        for _, bar in self.bars.values():
            bar.setValue(0)
            bar.setFormat("—")
        self._show_result(False)

    def _show_result(self, visible: bool) -> None:
        for widget in (self.lbl_badge, self.lbl_conf, self.bar_box):
            widget.setVisible(visible)
