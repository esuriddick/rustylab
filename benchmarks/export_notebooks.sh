#!/usr/bin/env bash

# Exit immediately if a command fails
set -e

# Navigate to the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate the virtual environment
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
else
    echo "Virtual environment not found at .venv/"
    exit 1
fi

# Convert all Jupyter notebooks in this directory to Markdown
jupyter nbconvert --to markdown *.ipynb
