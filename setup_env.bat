@echo off
echo Creating virtual environment...
python -m venv .venv --clear

echo Installing pip...
.venv\Scripts\python.exe -m ensurepip
.venv\Scripts\python.exe -m pip install --upgrade pip

echo Installing project dependencies...
.venv\Scripts\python.exe -m pip install numpy>=1.24.0 polars>=0.20.0 scipy>=1.10.0 beartype>=0.15.0 sentence-transformers>=2.2.0

echo Installing openai for demo...
.venv\Scripts\python.exe -m pip install openai

echo Installing project in editable mode...
.venv\Scripts\python.exe -m pip install -e .

echo Done!



