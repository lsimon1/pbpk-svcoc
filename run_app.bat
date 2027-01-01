@echo off
rem Portable launcher for the PPE SVOC Transdermal PBPK App.
rem Requires Python 3.10+ on PATH with requirements.txt installed:
rem   pip install -r requirements.txt
cd /d "%~dp0"
echo Starting PPE SVOC Transdermal PBPK App...
echo The app will open at http://localhost:8868
echo Keep this window open while using the app. Close it to stop.
python -m voila ppe_app.ipynb --port 8868 --no-browser
echo.
echo App stopped.
pause
