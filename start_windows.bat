@echo off
setlocal
cd /d "%~dp0"
echo ===========================================
echo   ModelCraft 3.1 - Studio Minimal
echo ===========================================
where py >nul 2>nul
if not errorlevel 1 (
    py -3.13 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON=py -3.13"
    )
)
if not defined PYTHON set "PYTHON=python"
if not exist ".venv\Scripts\python.exe" (
    echo Creating isolated Python environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 goto fail
)
echo Installing app requirements... (first launch only may require internet)
".venv\Scripts\python.exe" -m pip install --prefer-binary --timeout 120 --retries 5 -r requirements.txt
if errorlevel 1 goto fail
echo Launching Streamlit...
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b %errorlevel%
:fail
echo.
echo Setup failed. Check your internet connection and try again.
pause
exit /b 1
