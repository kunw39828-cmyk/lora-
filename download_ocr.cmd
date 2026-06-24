@echo off
chcp 65001 >nul
cd /d "%~dp0"

set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set http_proxy=
set https_proxy=
set NO_PROXY=*
set PIP_CONFIG_FILE=%~dp0pip_no_proxy.ini

echo.
echo ========================================
echo  OCR 一键安装（百度源，约 220MB）
echo ========================================
echo.
echo [重要] 请先完全退出 Clash/V2Ray 等代理！
echo.
.venv\Scripts\python.exe download_ocr_models.py
echo.
pause
