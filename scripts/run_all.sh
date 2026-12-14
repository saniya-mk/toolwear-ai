#!/usr/bin/env bash
# One-command setup, verification, training, testing, and dashboard launcher (Mac/Linux).
set -euo pipefail

SKIP_TESTS=0
SKIP_TRAIN=0

for arg in "$@"; do
  case "$arg" in
    --skip-tests|-SkipTests) SKIP_TESTS=1 ;;
    --skip-train|-SkipTrain) SKIP_TRAIN=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--skip-tests|-SkipTests] [--skip-train|-SkipTrain]" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/venv"
VENV_PY="$VENV_DIR/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[1/6] Creating Python virtual environment in venv/..."
  PYTHON_BIN="$(command -v python3 || command -v python)"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "[1/6] Using existing virtual environment in venv/"
fi

echo "[2/6] Installing runtime dependencies from requirements.txt..."
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r "$REPO_ROOT/requirements.txt"

SITE_PKGS="$("$VENV_PY" -c 'import site; print(site.getsitepackages()[0])')"
printf "%s\n" "$REPO_ROOT/src" > "$SITE_PKGS/toolwear_src.pth"

if [[ "$SKIP_TESTS" -eq 0 && -f "$REPO_ROOT/requirements-dev.txt" ]]; then
  echo "      Installing dev dependencies from requirements-dev.txt..."
  "$VENV_PY" -m pip install -r "$REPO_ROOT/requirements-dev.txt"
fi

HAS_RAW=0
if [[ -d "$REPO_ROOT/data/raw" ]]; then
  HAS_RAW=1
fi

echo "[3/6] Checking PHM2010 raw dataset layout..."
if [[ "$HAS_RAW" -eq 1 ]]; then
  "$VENV_PY" "$REPO_ROOT/scripts/check_data.py"
else
  echo "WARNING: data/raw/ not found; training (if enabled) will use clearly tagged synthetic fallback (Rule R2)."
fi

if [[ "$SKIP_TRAIN" -eq 0 ]]; then
  echo "[4/6] Building features and running LOCO training..."
  if [[ "$HAS_RAW" -eq 1 ]]; then
    "$VENV_PY" "$REPO_ROOT/scripts/build_features.py"
    "$VENV_PY" "$REPO_ROOT/scripts/run_training.py"
  else
    "$VENV_PY" "$REPO_ROOT/scripts/build_features.py" --synthetic
    "$VENV_PY" "$REPO_ROOT/scripts/run_training.py" --synthetic
  fi
else
  echo "[4/6] Skipping feature build and model training (--skip-train)."
fi

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  echo "[5/6] Running full pytest verification suite..."
  "$VENV_PY" -m pytest -v
else
  echo "[5/6] Skipping pytest suite (--skip-tests)."
fi

echo "[6/6] Launching ToolWearAI Streamlit Dashboard..."
exec "$VENV_PY" -m streamlit run "$REPO_ROOT/app/main.py"
