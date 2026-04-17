@echo off
cd /d "%~dp0"
echo Starting Stock ML Dashboard...
call venv\Scripts\activate
python -m streamlit run dashboard/app.py
pause
