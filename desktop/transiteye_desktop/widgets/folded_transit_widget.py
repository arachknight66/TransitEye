"""Phase-folded transit profile and residuals visualization widget."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from transiteye_desktop import theme
from transiteye_desktop.bundle_loader import LoadedCandidate
from transiteye_desktop.widgets.safe_graphics import SafeInfiniteLine


class FoldedTransitWidget(QWidget):
    """Displays phase-folded flux around mid-transit with backend-fitted model and residuals."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        theme.set_surface(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(theme.plot_heading(
            "Folded signal", ("measured flux", theme.STARLIGHT), ("trapezoid fit", theme.MODEL),
            ("physical fit", theme.VARIABILITY),
        ))

        self.glw = theme.new_canvas()
        layout.addWidget(self.glw)

        self.p_fold = self.glw.addPlot(row=0, col=0)
        theme.style_plot(self.p_fold, "Relative flux", None)
        self.p_fold.getAxis("bottom").setStyle(showValues=False)

        self.p_res = self.glw.addPlot(row=1, col=0)
        theme.style_plot(self.p_res, "Residual", "Time from mid-transit (hours)")
        theme.share_x_range(self.p_fold, self.p_res)
        self.glw.ci.layout.setRowStretchFactor(0, 4)
        self.glw.ci.layout.setRowStretchFactor(1, 1)

        # The star's light is a filled body, so the signal reads as light that goes missing.
        self.light_body = pg.PlotCurveItem(
            pen=pg.mkPen(None), brush=theme.LIGHT_BODY, fillLevel=0.0)
        self.light_body.setZValue(-10)
        self.p_fold.addItem(self.light_body, ignoreBounds=True)

        self.scatter_raw = pg.ScatterPlotItem(
            size=3, pen=None, brush=theme.rgba(theme.STARLIGHT, 85))
        self.scatter_binned = pg.ScatterPlotItem(
            size=8, pen=pg.mkPen(theme.PANEL, width=1.5), brush=theme.STARLIGHT)
        self.p_fold.addItem(self.scatter_raw)
        self.model_curve = self.p_fold.plot(pen=pg.mkPen(theme.MODEL, width=2.5))
        self.batman_curve = self.p_fold.plot(
            pen=pg.mkPen(theme.VARIABILITY, width=2.5, style=pg.QtCore.Qt.PenStyle.DashLine))
        self.p_fold.addItem(self.scatter_binned)

        self.res_scatter = pg.ScatterPlotItem(
            size=3, pen=None, brush=theme.rgba(theme.STARLIGHT, 85))
        self.res_zero = SafeInfiniteLine(pos=0.0, angle=0, pen=pg.mkPen(theme.MODEL, width=1.5))
        self.p_res.addItem(self.res_scatter)
        self.p_res.addItem(self.res_zero)
        self.lbl_residuals = theme.label("", "muted")
        self.lbl_residuals.setContentsMargins(12, 0, 12, 8)
        self.lbl_residuals.setVisible(False)
        layout.addWidget(self.lbl_residuals)

    def set_candidate(
        self,
        candidate: LoadedCandidate,
        times: np.ndarray,
        detrended_flux: np.ndarray,
    ) -> None:
        """Fold detrended light curve and backend-fitted models on candidate period and epoch."""
        if len(times) == 0:
            self.clear()
            return

        p = max(1e-6, candidate.period_days)
        t0 = candidate.epoch_days
        dur_h = candidate.duration_hours

        # Phase in hours from mid-transit: [-P/2, +P/2] * 24
        phase_days = (times - t0 + 0.5 * p) % p - 0.5 * p
        phase_hours = phase_days * 24.0

        # Zoom window: +/- 3.5 * duration
        window_h = max(2.0, 3.5 * dur_h)
        mask = (phase_hours >= -window_h) & (phase_hours <= window_h)
        if not np.any(mask):
            self.clear()
            return

        w_phase = phase_hours[mask]
        w_flux = detrended_flux[mask]

        # Sort by phase
        sort_idx = np.argsort(w_phase)
        w_phase = w_phase[sort_idx]
        w_flux = w_flux[sort_idx]

        self.scatter_raw.setData(w_phase, w_flux)

        # Compute binned phase curve for visual clarity
        nbins = 35
        bin_edges = np.linspace(-window_h, window_h, nbins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_means = []
        valid_centers = []

        for b_lo, b_hi, b_c in zip(bin_edges[:-1], bin_edges[1:], bin_centers, strict=False):
            b_mask = (w_phase >= b_lo) & (w_phase < b_hi)
            if np.any(b_mask):
                bin_means.append(float(np.median(w_flux[b_mask])))
                valid_centers.append(b_c)

        if valid_centers:
            self.scatter_binned.setData(np.asarray(valid_centers), np.asarray(bin_means))
            low, high = np.percentile(w_flux, [0.2, 99.8])
            low = min(float(low), min(bin_means))
            margin = 0.08 * max(float(high) - low, 1e-6)
            floor = low - margin
            self.light_body.setData(
                np.array([-window_h, *valid_centers, window_h]),
                np.array([bin_means[0], *bin_means, bin_means[-1]]),
                fillLevel=floor,
            )
            self.p_fold.setYRange(floor, float(high) + margin, padding=0)
        else:
            self.scatter_binned.clear()
            self.light_body.clear()

        # Render backend-fitted trapezoid and optional batman curves
        trap_arr = candidate.trapezoid_model_curve
        bat_arr = candidate.batman_model_curve
        primary_model_at_data = None

        if trap_arr is not None and len(trap_arr) == len(times):
            w_trap = trap_arr[mask][sort_idx]
            self.model_curve.setData(w_phase, w_trap)
            primary_model_at_data = w_trap
        else:
            self.model_curve.clear()

        if bat_arr is not None and len(bat_arr) == len(times):
            w_bat = bat_arr[mask][sort_idx]
            self.batman_curve.setData(w_phase, w_bat)
            primary_model_at_data = w_bat
        else:
            self.batman_curve.clear()

        if primary_model_at_data is None:
            self.res_scatter.clear()
            self._show_residual_note("No fit is available for this fold, so there are no residuals.")
        else:
            self.res_scatter.setData(w_phase, w_flux - primary_model_at_data)
            self._show_residual_note("")

        self.p_fold.setXRange(-window_h, window_h, padding=0.0)

    def clear(self) -> None:
        """Clear all phase-folded plots."""
        self.scatter_raw.clear()
        self.scatter_binned.clear()
        self.model_curve.clear()
        self.batman_curve.clear()
        self.light_body.clear()
        self.res_scatter.clear()
        self._show_residual_note("")

    def _show_residual_note(self, text: str) -> None:
        self.lbl_residuals.setText(text)
        self.lbl_residuals.setVisible(bool(text))
