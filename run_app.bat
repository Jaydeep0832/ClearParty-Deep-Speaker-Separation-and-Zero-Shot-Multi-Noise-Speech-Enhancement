@echo off
title ClearParty: Dual-Track Audio AI
cd /d "%~dp0"
echo Launching ClearParty Streamlit app at http://localhost:8501 ...
python -m streamlit run webapp.py --server.port 8501
pause
