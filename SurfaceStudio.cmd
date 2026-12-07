@echo off
setlocal
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0studio_entry.py" %*
) else (
    pythonw "%~dp0studio_entry.py" %*
)
