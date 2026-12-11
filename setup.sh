#!/usr/bin/env bash
# opStudio setup for macOS/Linux. llama-server must be installed separately
# (macOS: brew install llama.cpp) or use the llama-cpp-python backend.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m opstudio.fetch_llama "$@"
echo "Setup complete. Run ./start.sh to launch opStudio."
