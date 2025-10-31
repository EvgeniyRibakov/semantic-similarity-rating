Write-Host "Installing pip..."
& .\.venv\Scripts\python.exe -m ensurepip
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "Installing project dependencies..."
& .\.venv\Scripts\python.exe -m pip install numpy>=1.24.0 polars>=0.20.0 scipy>=1.10.0 beartype>=0.15.0 sentence-transformers>=2.2.0

Write-Host "Installing openai..."
& .\.venv\Scripts\python.exe -m pip install openai

Write-Host "Installing project..."
& .\.venv\Scripts\python.exe -m pip install -e .

Write-Host "Done!"



