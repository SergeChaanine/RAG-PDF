@echo off
cd /d "%~dp0"
python -m streamlit run pages/1_USEK_Website.py --server.fileWatcherType none
pause
