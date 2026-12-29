"""Check an installed TransitEye the way a new user meets it, on the packaged sample star.

Run it with an environment that has the built package and not the checkout. Without ``--desktop`` it
searches the sample from the command line and expects ``transiteye-desktop`` to explain what is
missing. With ``--desktop`` it runs the sample through the window.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PUBLISHED_PERIOD_DAYS = 3.811678  # WASP-154 b, NASA Exoplanet Archive


def check(condition: bool, message: str) -> None:
    print(("ok    " if condition else "FAIL  ") + message, flush=True)
    if not condition:
        raise SystemExit(1)


def check_command(folder: Path) -> None:
    # A short chain keeps this quick. Whether the posterior converges is not tested here.
    subprocess.run(["transiteye", "detect", "--sample", "--device", "cpu", "--mcmc-max-steps", "2000",
                    "--out", str(folder / "report")], check=True, cwd=folder)
    report = json.loads((folder / "report" / "report.json").read_text(encoding="utf-8"))
    (candidate,) = report["sectors"][0]["candidates"]
    period = candidate["candidate"]["period_days"]
    check(abs(period / PUBLISHED_PERIOD_DAYS - 1) < 1e-3, f"found the known planet at {period:.4f} d")
    check(candidate["vetting"]["status"] == "candidate", "it passed vetting")
    check(candidate["completeness_similar_stars"]["fraction"] is not None, "completeness is reported")
    check(candidate["completeness_this_star"] > 0.9, "completeness is calculated for the star itself")
    check("Not available." not in (folder / "report" / "report.html").read_text(encoding="utf-8"),
          "the HTML report is complete")


def check_missing_desktop() -> None:
    result = subprocess.run(["transiteye-desktop"], capture_output=True, text=True)
    check(result.returncode == 1 and "pip install" in result.stderr and "Traceback" not in result.stderr,
          "transiteye-desktop explains the missing packages")


def check_desktop() -> None:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from transiteye_desktop.main_window import TransitEyeMainWindow
    from transiteye_desktop.theme import apply_theme

    app = QApplication(sys.argv)
    apply_theme(app)
    window = TransitEyeMainWindow()
    outcome: list[str] = []

    def finish(message: str) -> None:
        outcome.append(message)
        QTimer.singleShot(500, app.quit)

    window._bridge.analysis_completed.connect(lambda *_: finish("completed"))
    window._bridge.analysis_failed.connect(lambda message: finish(f"failed: {message}"))
    QTimer.singleShot(1_500_000, lambda: finish("timed out"))
    window.show()
    QTimer.singleShot(0, window.start_sample)
    app.exec()
    check(outcome[0] == "completed", f"the sample analysis {outcome[0]}")
    check(window.candidate_table.table.rowCount() >= 1, "the window lists the signal")
    check("Planet candidate" in window.vetting_card.lbl_verdict.text(), "the window shows the verdict")
    period = window.vetting_card.fit_rows["period"].text()
    print(f"      period in the window: {period}", flush=True)  # the chain may not converge everywhere
    window.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", action="store_true")
    args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # a Windows console may lack the minus sign of an error bar
    import transiteye

    checkout = Path(__file__).resolve().parents[1]
    check(checkout / "src" not in Path(transiteye.__file__).resolve().parents, "using the installed package")
    if args.desktop:
        check_desktop()
        return
    with tempfile.TemporaryDirectory() as folder:
        check_command(Path(folder))
    check_missing_desktop()


if __name__ == "__main__":
    main()
