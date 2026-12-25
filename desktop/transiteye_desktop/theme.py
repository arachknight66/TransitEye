"""Colours, type and shared plot styling for the desktop application.

The palette follows the subject: measured starlight is drawn in the warm white of a Sun-like star,
fitted models in a cool blue, and the interface sits in the dusk between them. Status colours are
reserved for results that need attention and are never the only cue; the text always says the same.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PyQt6.QtWidgets import QApplication, QLabel, QWidget

DUSK = "#1C2438"  # window
PANEL = "#252F47"  # plots, tables and evidence
RAISED = "#34405E"  # controls and selected rows
RULE = "#44517099"
RULE_SOLID = "#3B4765"
INK = "#EEF1F8"
MUTED = "#AEB9D2"
STARLIGHT = "#F2D6A2"  # measurements
LIGHT_BODY = "#6E6049"  # the filled area under the folded light curve
MODEL = "#7CB8FF"  # fits and the selected period
VARIABILITY = "#B9A3EC"  # stellar variability and alias periods
GOOD = "#86D0A8"
CAUTION = "#F0B35F"
BAD = "#F2909B"

FONT_FAMILY = "IBM Plex Sans"
_FONT_DIR = Path(__file__).parent / "fonts"

STYLESHEET = f"""
QMainWindow, QDialog {{ background: {DUSK}; }}
QToolTip {{ background: {RAISED}; color: {INK}; border: 1px solid {MUTED}; padding: 6px; }}
QMenuBar {{ background: {DUSK}; padding: 2px 8px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {RAISED}; }}
QMenu {{ background: {PANEL}; border: 1px solid {RULE_SOLID}; padding: 4px; }}
QMenu::item {{ padding: 6px 28px 6px 16px; border-radius: 3px; }}
QMenu::item:selected {{ background: {RAISED}; }}
QMenu::item:disabled {{ color: #7F8AA6; }}
QMenu::separator {{ height: 1px; background: {RULE_SOLID}; margin: 4px 8px; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: {DUSK}; }}
QTabBar::tab {{
    color: {MUTED}; padding: 7px 4px; margin: 0 10px 0 16px;
    border: none; border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: {INK}; border-bottom-color: {STARLIGHT}; }}
QTabBar::tab:hover, QTabBar::tab:focus {{ color: {INK}; }}

QPushButton {{
    background: {RAISED}; color: {INK}; border: 1px solid transparent;
    border-radius: 5px; padding: 6px 14px;
}}
QPushButton:hover {{ background: #405075; }}
QPushButton:pressed {{ background: {PANEL}; }}
QPushButton:focus {{ border-color: {INK}; }}
QPushButton:disabled {{ background: {PANEL}; color: #7F8AA6; }}
QPushButton[role="primary"] {{ background: {STARLIGHT}; color: #1B2030; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: #FAE6C0; }}
QPushButton[role="primary"]:focus {{ border: 2px solid {MODEL}; padding: 5px 13px; }}
QPushButton[role="primary"]:disabled {{ background: {RAISED}; color: #97A2BD; }}

QLineEdit {{
    background: {PANEL}; border: 1px solid {RULE_SOLID}; border-radius: 5px; padding: 6px 8px;
}}
QLineEdit:focus {{ border-color: {MODEL}; }}

QTableWidget {{
    background: {PANEL}; alternate-background-color: {PANEL}; border: none;
    gridline-color: transparent; selection-background-color: {RAISED}; selection-color: {INK};
}}
QTableWidget::item {{ padding: 0 7px; border-bottom: 1px solid {RULE_SOLID}; }}
QHeaderView {{ background: {PANEL}; }}
QHeaderView::section {{
    background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {RULE_SOLID};
    padding: 6px 10px; font-weight: 400;
}}
QTableCornerButton::section {{ background: {PANEL}; border: none; }}

QScrollArea, QScrollArea > QWidget > QWidget#scrollBody {{ background: {PANEL}; border: none; }}
QSplitter::handle {{ background: {DUSK}; }}
QSplitter::handle:hover {{ background: {RAISED}; }}
QProgressBar {{
    background: {RULE_SOLID}; border: none; border-radius: 3px; text-align: center; color: {INK};
}}
QProgressBar::chunk {{ background: {MODEL}; border-radius: 3px; }}
QStatusBar {{ background: {DUSK}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 3px 14px; }}
QStatusBar::item {{ border: none; }}
QTextBrowser {{ background: {PANEL}; border: none; padding: 12px; }}

QWidget[surface="panel"] {{ background: {PANEL}; }}
QLabel[role="title"] {{ font-size: 21px; font-weight: 600; }}
QLabel[role="heading"] {{ font-size: 14px; font-weight: 600; }}
QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[tone="good"] {{ color: {GOOD}; }}
QLabel[tone="caution"] {{ color: {CAUTION}; }}
QLabel[tone="bad"] {{ color: {BAD}; }}
QLabel[tone="neutral"] {{ color: {MUTED}; }}
"""


def load_fonts() -> None:
    """Register the bundled typeface; Qt falls back to the system font if it is unavailable."""
    for path in sorted(_FONT_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(path))


def apply_theme(app: QApplication) -> None:
    """Style the whole application, including the native-drawn spin boxes and check boxes."""
    load_fonts()
    app.setStyle("Fusion")
    font = QFont(FONT_FAMILY)
    font.setPixelSize(13)
    app.setFont(font)

    palette = QPalette()
    role = QPalette.ColorRole
    for color_role, value in {
        role.Window: DUSK, role.WindowText: INK, role.Base: PANEL, role.AlternateBase: DUSK,
        role.ToolTipBase: RAISED, role.ToolTipText: INK, role.Text: INK, role.Button: RAISED,
        role.ButtonText: INK, role.BrightText: BAD, role.Link: MODEL, role.Highlight: MODEL,
        role.HighlightedText: DUSK, role.PlaceholderText: MUTED,
    }.items():
        palette.setColor(color_role, QColor(value))
    for color_role in (role.Text, role.ButtonText, role.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, color_role, QColor("#7F8AA6"))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


def set_property(widget, name: str, value: str) -> None:
    """Set a style property and repaint, because Qt does not restyle on property changes."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def label(text: str = "", role: str | None = None, *, wrap: bool = False) -> QLabel:
    """Create a label with one of the stylesheet's text roles."""
    result = QLabel(text)
    if role:
        result.setProperty("role", role)
    result.setWordWrap(wrap)
    return result


def plot_heading(title: str, *legend: tuple[str, str]) -> QLabel:
    """Create a plot heading whose legend entries are coloured like the marks they name."""
    entries = "".join(
        f'&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:{color}">■</span>&nbsp;'
        f'<span style="color:{MUTED}">{name}</span>'
        for name, color in legend
    )
    result = QLabel(f'<span style="font-size:14px; font-weight:600">{title}</span>{entries}')
    result.setTextFormat(Qt.TextFormat.RichText)
    result.setContentsMargins(12, 8, 12, 0)
    return result


def rgba(color: str, alpha: int) -> QColor:
    """Return a theme colour with the given opacity (0 to 255)."""
    result = QColor(color)
    result.setAlpha(alpha)
    return result


def set_surface(widget: QWidget) -> None:
    """Paint a plain widget in the panel colour, which Qt skips unless it is asked to."""
    widget.setProperty("surface", "panel")
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)


def share_x_range(first: pg.PlotItem, second: pg.PlotItem) -> None:
    """Keep two stacked plots on the same horizontal range.

    PyQtGraph's own axis link corrects for the plots' screen positions, which are stale while the
    page is hidden and would leave the plots slightly off centre.
    """
    first.sigXRangeChanged.connect(lambda _view, limits: second.setXRange(*limits, padding=0))
    second.sigXRangeChanged.connect(lambda _view, limits: first.setXRange(*limits, padding=0))


class PeriodAxis(pg.AxisItem):
    """Logarithmic axis labelled with plain periods in days instead of powers of ten."""

    _STEPS = (1, 2, 5, 3, 7, 1.5, 4)
    """Labels within a decade, most useful first."""
    _MIN_SPACING_PX = 34

    def tickValues(self, minVal: float, maxVal: float, size: float) -> list:  # noqa: N802, N803
        if not np.isfinite([minVal, maxVal]).all() or maxVal <= minVal:
            return []
        decades = range(int(np.floor(minVal)), int(np.ceil(maxVal)) + 1)
        spacing = self._MIN_SPACING_PX * (maxVal - minVal) / max(size, 1.0)
        shown: list[float] = []
        for step in self._STEPS:
            for decade in decades:
                tick = float(np.log10(step) + decade)
                if minVal <= tick <= maxVal and all(abs(tick - other) >= spacing for other in shown):
                    shown.append(tick)
        if len(shown) > 2:
            return [(1.0, sorted(shown))]
        return super().tickValues(minVal, maxVal, size)

    def tickStrings(self, values, scale: float, spacing: float) -> list[str]:
        return [f"{10.0 ** value:.4g}" for value in values]


def style_plot(plot: pg.PlotItem, left: str, bottom: str | None) -> None:
    """Apply the shared axis, grid and label style to a PyQtGraph plot."""
    tick_font = QFont(FONT_FAMILY)
    tick_font.setPixelSize(11)
    label_style = {"color": MUTED, "font-size": "12px"}
    for side, text in (("left", left), ("bottom", bottom)):
        axis = plot.getAxis(side)
        axis.enableAutoSIPrefix(False)
        axis.setPen(pg.mkPen(RULE_SOLID))
        axis.setTextPen(pg.mkPen(MUTED))
        axis.setTickFont(tick_font)
        axis.setStyle(tickLength=-4)
        if text:
            plot.setLabel(side, text, **label_style)
    plot.getAxis("left").setWidth(68)
    plot.showGrid(x=False, y=True, alpha=0.12)
    plot.hideButtons()


def new_canvas() -> pg.GraphicsLayoutWidget:
    """Create a plot canvas on the panel colour."""
    canvas = pg.GraphicsLayoutWidget()
    canvas.setBackground(PANEL)
    canvas.ci.setContentsMargins(4, 4, 14, 6)
    canvas.ci.setSpacing(2)
    return canvas
