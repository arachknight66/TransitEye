"""Synchronized raw and detrended light curve plot widget using PyQtGraph."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from transiteye_desktop import theme
from transiteye_desktop.bundle_loader import LoadedBundle
from transiteye_desktop.downsample import min_max_downsample
from transiteye_desktop.widgets.safe_graphics import SafeInfiniteLine

GAP_DAYS = 0.2
"""Longest spacing still joined by a line; wider breaks hold no observations."""


def _connections(times: np.ndarray) -> np.ndarray:
    """Join neighbouring samples except across gaps in the observations."""
    joined = np.zeros(len(times), dtype=np.int32)
    joined[:-1] = np.diff(times) < GAP_DAYS
    return joined


class LightCurvePlotWidget(QWidget):
    """Displays raw light curve with biweight trend and detrended normalized flux."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        theme.set_surface(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(theme.plot_heading(
            "Light curve", ("measured flux", theme.STARLIGHT), ("slow trend", theme.VARIABILITY),
            ("flagged data", theme.BAD), ("predicted events", theme.MODEL),
        ))

        self.glw = theme.new_canvas()
        layout.addWidget(self.glw)

        # Raw flux and trend share the time axis with the detrended flux below.
        self.p_raw = self.glw.addPlot(row=0, col=0)
        theme.style_plot(self.p_raw, "Flux", None)
        self.p_raw.getAxis("bottom").setStyle(showValues=False)
        self.p_detrend = self.glw.addPlot(row=1, col=0)
        theme.style_plot(self.p_detrend, "Detrended", "Time (BJD − 2457000, days)")
        theme.share_x_range(self.p_raw, self.p_detrend)

        self.raw_curve = self.p_raw.plot(pen=pg.mkPen(theme.STARLIGHT, width=1))
        self.trend_curve = self.p_raw.plot(pen=pg.mkPen(theme.VARIABILITY, width=2.5))
        self.masked_scatter = pg.ScatterPlotItem(size=4, pen=None, brush=theme.rgba(theme.BAD, 170))
        self.p_raw.addItem(self.masked_scatter)

        self.detrend_curve = self.p_detrend.plot(pen=pg.mkPen(theme.STARLIGHT, width=1))
        self.baseline_line = SafeInfiniteLine(
            pos=1.0, angle=0, pen=pg.mkPen(theme.MUTED, style=pg.QtCore.Qt.PenStyle.DashLine))
        self.p_detrend.addItem(self.baseline_line)

        # Transit highlight regions
        self._highlight_items: list[pg.LinearRegionItem] = []

    def set_bundle(self, bundle: LoadedBundle) -> None:
        """Render light curve data from a loaded bundle."""
        self.clear_highlights()
        t = bundle.times
        if len(t) == 0:
            self.clear()
            return

        for curve, flux in (
            (self.raw_curve, bundle.raw_flux),
            (self.trend_curve, bundle.trend_flux),
            (self.detrend_curve, bundle.detrended_flux),
        ):
            t_shown, f_shown = min_max_downsample(t, flux, target_points=4000)
            curve.setData(t_shown, f_shown, connect=_connections(t_shown))

        bad_mask = ~bundle.quality_mask
        if len(bad_mask) == len(t) and np.any(bad_mask):
            self.masked_scatter.setData(t[bad_mask], bundle.raw_flux[bad_mask])
        else:
            self.masked_scatter.clear()

        self.p_raw.autoRange()
        self.p_detrend.autoRange()

    def highlight_candidate_transits(
        self,
        period: float,
        epoch: float,
        duration_hours: float,
        t_min: float,
        t_max: float,
    ) -> None:
        """Mark the predicted events of the selected signal on both light curves."""
        self.clear_highlights()
        if period <= 0 or duration_hours <= 0:
            return

        dur_days = duration_hours / 24.0
        k_min = int(np.floor((t_min - epoch) / period))
        k_max = int(np.ceil((t_max - epoch) / period))

        for k in range(k_min, k_max + 1):
            t_center = epoch + k * period
            if t_min <= t_center <= t_max:
                region = pg.LinearRegionItem(
                    values=[t_center - dur_days / 2.0, t_center + dur_days / 2.0],
                    brush=theme.rgba(theme.MODEL, 70),
                    pen=pg.mkPen(None),
                    movable=False,
                )
                region.setZValue(-10)
                self.p_detrend.addItem(region)
                self._highlight_items.append(region)

    def clear_highlights(self) -> None:
        """Remove candidate transit windows."""
        for item in self._highlight_items:
            self.p_detrend.removeItem(item)
        self._highlight_items.clear()

    def clear(self) -> None:
        """Clear all curves."""
        self.raw_curve.clear()
        self.trend_curve.clear()
        self.detrend_curve.clear()
        self.masked_scatter.clear()
        self.clear_highlights()
