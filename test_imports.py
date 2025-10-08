"""
test_imports.py

Run this script after installing dependencies to verify that all required
libraries are installed and importable in the active Python environment.

Usage:
  source .venv_fest/bin/activate
  python test_imports.py
"""

print("--- Checking required imports ---")

try:
    import torch
    import pandas
    import numpy
    import sklearn
    import pyarrow
    import streamlit
    import dotenv
    import gymnasium
    import langchain
    import langchain_core
    import langchain_google_genai
    import google.generativeai
    import nltk
    print("✅ All libraries imported successfully!")
except ImportError as e:
    print(f"❌ Failed to import a required library. Error: {e}")
    print("\nPlease ensure you have activated the virtual environment and installed all packages from requirements.txt.")