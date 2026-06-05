#!/bin/bash
# run_tests.sh — run all 39 assignment tests on Mac/Linux
#
# WHAT THIS SCRIPT DOES:
#   1. Goes to the project folder (same folder as this script)
#   2. Checks that the virtual environment exists and Python works
#   3. Runs pytest on test_app.py with live output so you see progress
#
# HOW TO USE:
#   ./run_tests.sh
#
# NOTE: The first test run downloads real data from Wikipedia (about 30–60 seconds).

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

# Print a message so the user knows tests are starting and have not frozen.
echo "Starting museum assignment tests..."
# Warn that the first run may take longer because it downloads from Wikipedia.
echo "(First run downloads Wikipedia — usually 30–60 seconds.)"
# Print a blank line to separate sections in the output.
echo

# Check whether the .venv folder exists before trying to activate it.
if [ ! -d ".venv" ]; then
    # Tell the user how to create the virtual environment if it is missing.
    echo "No .venv found. Create one first:"
    echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    # Stop the script with an error code because tests cannot run without .venv.
    exit 1
fi

# Activate the project's virtual environment so pytest and packages are available.
source .venv/bin/activate

# Run a tiny Python command to check that the venv Python starts and responds.
if ! python -c "print('Python OK')" 2>/dev/null; then
    # Tell the user how to fix a broken virtual environment.
    echo "Python in .venv is not responding. Recreate the virtual environment:"
    echo "  rm -rf .venv && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    # Stop the script because a broken Python cannot run tests.
    exit 1
fi

# Run all tests in test_app.py with verbose names (-v) and live print output (-s).
# python -m pytest uses the venv Python directly instead of a wrapper script.
# --tb=short shows shorter error messages if a test fails.
# "$@" passes through any extra flags you add, e.g. ./run_tests.sh -k plot
python -m pytest test_app.py -v -s --tb=short "$@"
