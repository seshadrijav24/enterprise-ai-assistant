@echo off
REM launch-server.cmd
REM Starts the FastAPI server detached, with stdout+stderr captured to server.log.
REM Using a batch file avoids the nested-quoting problems of the VBScript launcher.

cd /d "%~dp0"

REM `start "" /B` launches without a new window and returns immediately,
REM so the server is not tied to whoever called this script.
start "enterprise-ai-assistant" /B ".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 >> server.log 2>&1
