@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-streamlit\Scripts\python.exe" (
    echo Run setup_streamlit.bat first.
    pause
    exit /b 1
)
".venv-streamlit\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
if errorlevel 1 pause
