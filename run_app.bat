@echo off
REM Launch the Kaduna AOD & Solar Flux Streamlit Dashboard
cd /d "%~dp0"
python -m streamlit run streamlit_app/app.py
pause
