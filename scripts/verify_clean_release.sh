#!/usr/bin/env bash
set -euo pipefail

echo "=========================================================="
echo "TransitEye Clean-Room Release Verification Suite"
echo "=========================================================="

# 1. Dependency lock verification
echo "[1/5] Verifying dependency lock..."
uv sync --locked --all-extras

# 2. Code style and lint check
echo "[2/5] Running ruff lint and format check..."
uv run ruff check .

# 3. Headless test suite (including scientific backend, desktop UI, architecture boundary)
echo "[3/5] Running full test suite headlessly..."
QT_QPA_PLATFORM=offscreen uv run pytest

# 4. CLI entry points
echo "[4/5] Verifying CLI entrypoints..."
uv run python -m transiteye --help > /dev/null
uv run transiteye --help > /dev/null

# 5. Git clean state check (no large datasets tracked in git)
echo "[5/5] Checking Git hygiene..."
# The packaged sample star is the one allowed exception (see PLAN.md, "Make it run anywhere").
TRACKED_LARGE=$(git ls-files "*.fits" "*.fits.gz" "*.db" "*.parquet" "*.npz" \
    ":!src/transiteye/data/sample_wasp154_s0092.fits.gz")
if [ -n "${TRACKED_LARGE}" ]; then
    echo "ERROR: Large or generated data files are tracked in Git:"
    echo "${TRACKED_LARGE}"
    exit 1
fi

echo "=========================================================="
echo "SUCCESS: TransitEye clean-room release verification passed!"
echo "=========================================================="
