@echo off
chcp 65001 >nul
cd /d "%~dp0"

set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set NO_PROXY=*

echo.
.venv\Scripts\python.exe download_ocr_models.py --check
echo.
pause
