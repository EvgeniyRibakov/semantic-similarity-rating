import subprocess
import sys
import os

venv_python = os.path.join(".venv", "Scripts", "python.exe")

print("Installing pip...")
subprocess.check_call([venv_python, "-m", "ensurepip"])
subprocess.check_call([venv_python, "-m", "pip", "install", "--upgrade", "pip"])

print("\nInstalling project dependencies...")
deps = [
    "numpy>=1.24.0",
    "polars>=0.20.0", 
    "scipy>=1.10.0",
    "beartype>=0.15.0",
    "sentence-transformers>=2.2.0"
]
subprocess.check_call([venv_python, "-m", "pip", "install"] + deps)

print("\nInstalling openai for demo...")
subprocess.check_call([venv_python, "-m", "pip", "install", "openai"])

print("\nInstalling project in editable mode...")
subprocess.check_call([venv_python, "-m", "pip", "install", "-e", "."])

print("\nDone! All dependencies installed.")



