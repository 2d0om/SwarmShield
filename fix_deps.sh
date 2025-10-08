#!/bin/bash
#
# Script to create a virtual environment and install dependencies for the AI CyberFest project.
#
# Usage:
# 1. Make it executable: chmod +x fix_deps.sh
# 2. Run it: ./fix_deps.sh
#

PYTHON_VERSION="3.10"
VENV_NAME=".venv_fest" # Using a consistent name

echo "--- Creating Python ${PYTHON_VERSION} virtual environment: ${VENV_NAME} ---"
python${PYTHON_VERSION} -m venv ${VENV_NAME}

echo "--- Activating virtual environment and installing dependencies ---"
source "${VENV_NAME}/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

echo "--- Setup complete. To activate the environment, run: source ${VENV_NAME}/bin/activate ---"