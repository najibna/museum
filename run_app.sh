#!/bin/bash
# run_app.sh — run the museum assignment program on Mac/Linux
#
# WHAT THIS SCRIPT DOES:
#   1. Goes to the project folder (same folder as this script)
#   2. Activates the Python virtual environment (.venv)
#   3. Runs app.py, which downloads museums, joins data, trains ML, and saves output
#
# HOW TO USE:
#   ./run_app.sh

# Tell bash to stop immediately if any command fails, so errors are not hidden.
set -e
# Change directory to the folder where this script lives, no matter where you run it from.
cd "$(dirname "$0")"

# Tell Python to print output right away instead of waiting for a buffer to fill up.
export PYTHONUNBUFFERED=1

# Some Mac setups with Homebrew Python need this extra library path for XML parsing.
if [ -d "/opt/homebrew/opt/expat/lib" ]; then
    # Add Homebrew's expat library folder to DYLD_LIBRARY_PATH so Python can load pyexpat.
    export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

# Activate the project's virtual environment so we use the installed packages (pandas, etc.).
source .venv/bin/activate
# Run the main Python program, which executes main() in app.py.
python app.py
