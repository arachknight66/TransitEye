"""Measured values, eclipse checks and source localization of the selected signal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from transiteye_desktop import theme
from transiteye_desktop.bundle_loader import LoadedBundle, LoadedCandidate
from transiteye_desktop.report_loader import (
    LoadedReport,
    error_bar,
    fit_note,
    found_chance,
    verdict_text,
)

FITTED = {
    "period": "Period (days)", "t0": "Mid-transit (BJD − 2457000)", "k": "Planet / star radius",
    "b": "Impact parameter", "rho_star": "Star density (g/cm³)", "radius_rearth": "Radius (Earth radii)",
}


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


class VettingCard(QWidget):
    """Shows measured values with their intervals, and the checks on where the dip comes from."""

    ASSESSMENTS = {
        "target_consistent": ("The dip is consistent with the target star.", "good"),
        "blend_suspected": ("A neighbouring star may be causing the dip.", "bad"),
        "unresolved": ("The source of the dip is unresolved.", "caution"),
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.report_pending = False  # the verdict is still being worked out
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(theme.label("Verdict", "heading"))
        self.lbl_verdict = theme.label("", wrap=True)
        self.lbl_verdict.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_verdict)
        self.lbl_found_chance = theme.label("", "muted", wrap=True)
        layout.addWidget(self.lbl_found_chance)

        layout.addSpacing(8)
        layout.addWidget(theme.label("Checks", "heading"))
        self.lbl_badge = theme.label("Not assessed", wrap=True)
        layout.addWidget(self.lbl_badge)
        checks = self._grid(layout)
        self.lbl_odd_even = self._row(
            checks, "Odd and even events differ by",
            "A large difference in depth suggests an eclipsing binary at twice the period.")
        self.lbl_secondary = self._row(
            checks, "Deepest secondary dip",
            "A significant second dip suggests that the companion shines, as a star does.")
        self.lbl_density = self._row(
            checks, "Transit density against the star's",
            "Difference between the density implied by the transit shape and the catalogued star.")
        self.lbl_radius = self._row(
            checks, "Companion radius",
            "Radius of the transiting body, using the catalogued stellar radius.")
        self.lbl_offset = self._row(
            checks, "Dimming source offset",
            "Distance of the dimming source from the centre of light outside the dip.")
        self.lbl_shift = self._row(checks, "Centroid shift in the dip")
        self.lbl_crowdsap = self._row(
            checks, "Target's share of light (CROWDSAP)",
            "Fraction of the light in the aperture that comes from the target.")
        self.lbl_ratio = self._row(
            checks, "SAP / PDCSAP depth ratio",
            "A ratio far from 1 means the dip changes with the light-curve processing.")

        layout.addSpacing(8)
        layout.addWidget(theme.label("Measured values", "heading"))
        measured = self._grid(layout)
        self.lbl_period_ci = self._row(measured, "Period (days)")
        self.lbl_depth_ci = self._row(measured, "Depth (ppm)")
        self.lbl_depths = self._row(
            measured, "Depth, measured / undiluted",
            "The undiluted depth corrects for light from neighbouring stars in the aperture.")
        self.lbl_exposure = self._row(measured, "Exposure used in fit")

        layout.addSpacing(8)
        layout.addWidget(theme.label("Error bars of the transit fit", "heading"))
        self.lbl_fit_note = theme.label("", "muted", wrap=True)
        layout.addWidget(self.lbl_fit_note)
        fitted = self._grid(layout)
        self.fit_rows = {name: self._row(fitted, text, "Median and the range that holds 68%.")
                         for name, text in FITTED.items()}

        # Pixel images are shown only when the result has a target pixel file.
        self.tpf_glw = theme.new_canvas()
        self.tpf_glw.setFixedHeight(170)
        self.p_tpf = self.tpf_glw.addPlot(title="Aperture image")
        self.p_diff = self.tpf_glw.addPlot(title="Light lost in the dip")
        for plot in (self.p_tpf, self.p_diff):
            plot.setAspectLocked(True)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.hideButtons()
        self.img_tpf = pg.ImageItem()
        self.img_diff = pg.ImageItem()
        self.p_tpf.addItem(self.img_tpf)
        self.p_diff.addItem(self.img_diff)

        target_pen = pg.mkPen(theme.MODEL, width=2)
        self.tpf_target_cross = pg.ScatterPlotItem(size=14, pen=target_pen, symbol="+")
        self.diff_target_cross = pg.ScatterPlotItem(size=14, pen=target_pen, symbol="+")
        self.diff_centroid_marker = pg.ScatterPlotItem(
            size=12, pen=pg.mkPen(theme.BAD, width=2), brush=theme.rgba(theme.BAD, 100), symbol="o")
        self.p_tpf.addItem(self.tpf_target_cross)
        self.p_diff.addItem(self.diff_target_cross)
        self.p_diff.addItem(self.diff_centroid_marker)
        layout.addWidget(self.tpf_glw)
        self.clear()

    @staticmethod
    def _grid(layout: QVBoxLayout) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        return grid

    @staticmethod
    def _row(grid: QGridLayout, name: str, tip: str = "") -> QLabel:
        row = grid.rowCount()
        title = theme.label(name, "muted", wrap=True)
        value = theme.label("—", wrap=True)
        value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for widget in (title, value):
            widget.setToolTip(tip)
        grid.addWidget(title, row, 0, Qt.AlignmentFlag.AlignTop)
        grid.addWidget(value, row, 1, Qt.AlignmentFlag.AlignTop)
        return value

    @staticmethod
    def _exposure_text(metadata: dict[str, Any]) -> str:
        """Describe the exposure the fit used; older bundles record only the assumed setting."""
        settings = metadata.get("analysis_settings") or {}
        days = metadata.get("fit_exposure_days")
        source = metadata.get("fit_exposure_source")
        if days is None:
            days = settings.get("trapezoid_exposure_days")
            source = settings.get("exposure_status")
        if days is None:
            return "not recorded"
        if source == "user_supplied":
            origin = "supplied"
        elif source is None or source.startswith("assumed") or source == "fixed_assumption_unverified":
            origin = "unverified assumption"
        else:
            origin = "from the light-curve file"
        return f"{float(days) * 86400:.1f} s ({origin})"

    @staticmethod
    def _format_ci(param_intervals: dict[str, Any], fmt: str = ".4f") -> str:
        if not isinstance(param_intervals, dict):
            return "—"
        ci68 = param_intervals.get("68")
        ci95 = param_intervals.get("95")
        parts: list[str] = []
        if isinstance(ci68, dict) and ci68.get("lower") is not None and ci68.get("upper") is not None:
            parts.append(f"{float(ci68['lower']):{fmt}} to {float(ci68['upper']):{fmt}} (68%)")
        elif isinstance(ci68, dict) and ci68.get("missing_reason"):
            parts.append(f"68% ({ci68['missing_reason']})")
        if isinstance(ci95, dict) and ci95.get("lower") is not None and ci95.get("upper") is not None:
            parts.append(f"{float(ci95['lower']):{fmt}} to {float(ci95['upper']):{fmt}} (95%)")
        return "\n".join(parts) if parts else "—"

    def _set_report(self, entry: dict[str, Any] | None) -> None:
        """Show what the full report says about the signal."""
        text, tone = verdict_text(entry)
        if entry is None and self.report_pending:
            text = "Being worked out. The error bars take longest."
        self.lbl_verdict.setText(text)
        theme.set_property(self.lbl_verdict, "tone", tone)
        chance = found_chance(entry)
        self.lbl_found_chance.setText(f"Chance that this search finds such a planet: {chance}." if chance else "")
        self.lbl_found_chance.setVisible(chance is not None)
        self.lbl_fit_note.setText(fit_note(entry) or "Median and 68% range.")
        for name, label in self.fit_rows.items():
            label.setText(error_bar(entry, name) or "—")

    def set_data(self, bundle: LoadedBundle, candidate: LoadedCandidate | None,
                 report: LoadedReport | None = None) -> None:
        """Update vetting card from the candidate, the bundle's pixel arrays and the report."""
        if candidate is None:
            self.clear()
            return
        self._set_report(report.entry(candidate.candidate_id) if report else None)

        self.lbl_exposure.setText(self._exposure_text(bundle.metadata))

        text, tone = self.ASSESSMENTS.get(candidate.source_assessment, ("Not assessed", "neutral"))
        self.lbl_badge.setText(text)
        theme.set_property(self.lbl_badge, "tone", tone)

        raw = candidate.raw_data
        reasons = bundle.metadata.get("missing_reasons") or {}

        def missing(name: str) -> str:
            reason = reasons.get(f"{candidate.candidate_id}.{name}")
            return f"— ({reason.replace('_', ' ')})" if reason else "—"

        odd_even = _finite(raw.get("odd_even_depth_z"))
        self.lbl_odd_even.setText(missing("odd_even") if odd_even is None else f"{abs(odd_even):.1f} σ")

        depth, snr, phase = (
            _finite(raw.get(f"secondary_{key}")) for key in ("depth_ppm", "snr", "phase"))
        if depth is None or snr is None:
            self.lbl_secondary.setText(missing("secondary"))
        else:
            where = "" if phase is None else f", phase {phase:.2f}"
            self.lbl_secondary.setText(f"{depth:.0f} ppm, SNR {snr:.1f}{where}")

        density = _finite(raw.get("stellar_density_z"))
        self.lbl_density.setText(
            missing("stellar_density") if density is None else f"{abs(density):.1f} σ apart")
        radius = _finite(raw.get("companion_radius_rearth"))
        self.lbl_radius.setText(
            missing("stellar_density") if radius is None else f"{radius:.1f} Earth radii")

        offset = _finite(raw.get("centroid_source_offset_arcsec"))
        offset_error = _finite(raw.get("centroid_source_offset_sigma_arcsec"))
        if offset is None:
            self.lbl_offset.setText("—")
        else:
            error = "" if offset_error is None else f" ± {offset_error:.1f}"
            self.lbl_offset.setText(f"{offset:.1f}{error} arcsec")

        shift_sigma = _finite(raw.get("centroid_shift_sigma"))
        shift_arcsec = _finite(raw.get("centroid_shift_arcsec"))
        if shift_sigma is None:
            self.lbl_shift.setText("—")
        else:
            size = "" if shift_arcsec is None else f" ({shift_arcsec:.1f} arcsec)"
            self.lbl_shift.setText(f"{shift_sigma:.1f} σ{size}")

        crowdsap = _finite(raw.get("crowdsap_value"))
        self.lbl_crowdsap.setText(missing("crowdsap") if crowdsap is None else f"{crowdsap:.3f}")
        ratio = _finite(raw.get("sap_to_pdcsap_depth_ratio"))
        self.lbl_ratio.setText(
            missing("sap_to_pdcsap_depth_ratio") if ratio is None else f"{ratio:.2f}")

        undiluted = candidate.dilution_corrected_depth_ppm
        self.lbl_depths.setText(
            f"{candidate.depth_ppm:.1f} / " + ("—" if undiluted is None else f"{undiluted:.1f}"))
        self.lbl_period_ci.setText(f"{candidate.period_days:.5f}\n" +
            self._format_ci(candidate.parameter_intervals.get("period_days", {}), ".5f"))
        self.lbl_depth_ci.setText(f"{candidate.depth_ppm:.0f}\n" +
            self._format_ci(candidate.parameter_intervals.get("depth_ppm", {}), ".0f"))

        # Display TPF stamps if present in candidate or bundle
        stamp = candidate.tpf_stamp if candidate.tpf_stamp is not None else bundle.tpf_stamp
        diff = candidate.tpf_diff if candidate.tpf_diff is not None else bundle.tpf_diff

        if stamp is not None and stamp.ndim == 2:
            self.tpf_glw.setVisible(True)
            self.img_tpf.setImage(stamp)
            rows, cols = stamp.shape
            t_col, t_row = cols / 2.0, rows / 2.0
            self.tpf_target_cross.setData([t_col], [t_row])
            self.diff_target_cross.setData([t_col], [t_row])

            if diff is not None and diff.ndim == 2:
                self.img_diff.setImage(diff)
                diff_offset_px = candidate.raw_data.get("difference_image_offset_pixels")
                if (
                    diff_offset_px is not None
                    and not np.isnan(float(diff_offset_px))
                    and float(diff_offset_px) > 0
                ):
                    pos_d = np.maximum(0.0, diff)
                    tot_d = float(np.sum(pos_d))
                    if tot_d > 1e-6:
                        y_grid, x_grid = np.mgrid[0:rows, 0:cols]
                        c_x = float(np.sum(x_grid * pos_d) / tot_d)
                        c_y = float(np.sum(y_grid * pos_d) / tot_d)
                        self.diff_centroid_marker.setData([c_x], [c_y])
                    else:
                        self.diff_centroid_marker.clear()
                else:
                    self.diff_centroid_marker.clear()
            else:
                self.img_diff.clear()
                self.diff_centroid_marker.clear()
        else:
            self.tpf_glw.setVisible(False)
            self.tpf_target_cross.clear()
            self.diff_target_cross.clear()
            self.diff_centroid_marker.clear()

    def clear(self) -> None:
        """Reset vetting card to blank state."""
        self._set_report(None)
        self.lbl_badge.setText("Not assessed")
        theme.set_property(self.lbl_badge, "tone", "neutral")
        for value in (
            self.lbl_period_ci, self.lbl_depth_ci, self.lbl_depths, self.lbl_exposure,
            self.lbl_odd_even, self.lbl_secondary, self.lbl_density, self.lbl_radius, self.lbl_offset, self.lbl_shift,
            self.lbl_crowdsap, self.lbl_ratio,
        ):
            value.setText("—")
        self.tpf_glw.setVisible(False)
        self.img_tpf.clear()
        self.img_diff.clear()
        self.tpf_target_cross.clear()
        self.diff_target_cross.clear()
        self.diff_centroid_marker.clear()
