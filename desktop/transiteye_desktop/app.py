"""Desktop application entrypoint for TransitEye."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from transiteye_desktop.main_window import TransitEyeMainWindow
from transiteye_desktop.theme import apply_theme


def main() -> int:
    """Launch the TransitEye Desktop Application."""
    parser = argparse.ArgumentParser(description="TransitEye Desktop Application")
    parser.add_argument("--file", type=Path, default=None, help="Initial TESS light-curve FITS file to load")
    parser.add_argument("--bundle", type=Path, default=None, help="Initial result bundle directory to display")
    parser.add_argument("--tpf", type=Path, default=None, help="Companion Target Pixel File (TPF)")
    parser.add_argument("--demo", action="store_true", help="Analyze a local sample light curve")
    parser.add_argument("--demo-file", type=Path, help="Use this FITS file as the sample")
    args = parser.parse_args()
    if args.demo_file and not args.demo:
        parser.error("--demo-file requires --demo")
    if args.demo and (args.file or args.bundle or args.tpf):
        parser.error("--demo cannot be combined with --file, --bundle, or --tpf")

    app = QApplication(sys.argv)
    app.setApplicationName("TransitEye")
    apply_theme(app)

    window = TransitEyeMainWindow()
    if args.file and args.file.exists():
        window.select_input(args.file, args.tpf if args.tpf and args.tpf.exists() else None)
    elif args.bundle and args.bundle.is_dir():
        window.display_bundle_from_path(args.bundle)

    window.show()
    if args.demo:
        QTimer.singleShot(0, lambda: window.start_sample(args.demo_file))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
