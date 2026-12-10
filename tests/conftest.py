"""Shared pytest configuration."""

import gc

import pytest


@pytest.fixture(autouse=True)
def _deterministic_qt_teardown(request):
    """Destroy a Qt test's widgets before the next test starts.

    pytest-qt closes widgets and schedules ``deleteLater`` at teardown, but the deletion then
    happens whenever the next test next spins the event loop, interleaved with Python's garbage
    collector. CI segfaulted that way inside a later test: a PyQtGraph ``LabelItem`` handled a
    resize after its C++ ``QGraphicsTextItem`` had been freed. Flushing deferred deletes and
    collecting garbage here makes destruction happen at one fixed point, between tests.
    """
    yield
    if "qtbot" not in request.fixturenames:
        return
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()
    gc.collect()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    app.processEvents()
