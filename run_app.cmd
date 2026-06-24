@echo off
chcp 65001 >nul
cd /d "%~dp0"

set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set NO_PROXY=*
set GRADIO_ANALYTICS_ENABLED=False
set PYTHONUTF8=1
set OCR_TIMEOUT=90
set OCR_TIMEOUT_QUICK=25
set OCR_MAX_SIDE=1280
set OCR_USE_GPU=0

echo ========================================
echo  Qwen3-MS 医疗助手
echo ========================================
echo.

REM 关闭占用 7860 端口的旧 python（仅 LISTENING）
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":7860" ^| findstr "LISTENING"') do (
    echo 关闭旧进程 PID=%%p （占用 7860）
    taskkill /F /PID %%p >nul 2>&1
)

echo 正在启动，请看下方打印的浏览器地址...
echo.
.venv\Scripts\python.exe app_gradio.py
echo.
echo 程序已退出
pause
