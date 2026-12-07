#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"

echo "[1/5] Creating virtual environment (if missing)..."
if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

echo "[2/5] Activating environment..."
source "${VENV_DIR}/bin/activate"

echo "[3/5] Installing/updating dependencies..."
pip install -r "${PROJECT_DIR}/requirements.txt"

echo "[4/5] Running full ML pipeline..."
PYTHONPATH="${PROJECT_DIR}/src" python "${PROJECT_DIR}/src/pipeline.py"

echo "[5/5] Launching Streamlit demo..."
echo "Open the local URL shown below in your browser."
streamlit run "${PROJECT_DIR}/src/app.py"
