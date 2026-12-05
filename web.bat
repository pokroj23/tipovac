@echo off
cd /d "%~dp0"
echo Tipovac bezi na http://localhost:8501  (zavrenim okna aplikaci vypnes)
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8501"
".venv\Scripts\streamlit.exe" run web.py
