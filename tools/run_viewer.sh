#!/usr/bin/env bash
# Start the interactive scene viewer. Creates tools/.venv with the GUI packages on first use.
# Arguments are passed through, e.g.  tools/run_viewer.sh --host user@gpu-server
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -x .venv/bin/python ] || { $PY -m venv .venv && .venv/bin/pip install -q -r requirements-viewer.txt; }
exec .venv/bin/python scene_viewer.py "$@"
