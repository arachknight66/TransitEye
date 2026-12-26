"""Console entry point that explains a missing desktop dependency instead of crashing."""

from __future__ import annotations

import sys

DESKTOP_PACKAGES = ("PyQt6", "pyqtgraph")


def main() -> int:
    """Start the desktop, or say how to install what it needs."""
    try:
        from transiteye_desktop.app import main as run_app
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] not in DESKTOP_PACKAGES:
            raise
        print(
            f"The desktop app needs {' and '.join(DESKTOP_PACKAGES)}, and {error.name} is not "
            "installed.\nInstall them with: python -m pip install \"pyqt6>=6.7,<7\" "
            "\"pyqtgraph>=0.13,<1\"\nThe `transiteye` command works without them.",
            file=sys.stderr,
        )
        return 1
    return run_app()


if __name__ == "__main__":
    sys.exit(main())
