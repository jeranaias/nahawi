@echo off
cd /d c:\nahawi\web\backend
python -m uvicorn main:app --reload --port 8000
pause
