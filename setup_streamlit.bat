@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-streamlit\Scripts\python.exe" (
    py -3.12 -m venv .venv-streamlit
    if errorlevel 1 (
        echo Python 3.12 was not found. Install Python 3.12 x64 from python.org or use py install 3.12.
        pause
        exit /b 1
    )
)
set "PY=.venv-streamlit\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip || goto :failed
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :failed
"%PY%" -m pip install -r requirements-app.txt || goto :failed
"%PY%" -m pip check || goto :failed
"%PY%" -c "import torch, ultralytics, streamlit; print('PyTorch:',torch.__version__,'Ultralytics:',ultralytics.__version__,'Streamlit:',streamlit.__version__)" || goto :failed
echo Setup completed. Double-click run_streamlit.bat to start the app.
pause
exit /b 0
:failed
echo Setup failed. Check the error above and your internet connection.
pause
exit /b 1
