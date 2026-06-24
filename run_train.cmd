@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo === Qwen3-MS 训练 (日志: train.log) ===
set PYTHONUTF8=1
set SKIP_INFER=1
set RESUME=1
set TRAIN_LOG=train.log
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1

echo 日志实时写入: %CD%\train.log
echo 另开窗口查看: powershell -Command "Get-Content train.log -Wait -Tail 20"
echo.

.venv\Scripts\python.exe -u train_lora_inference.py
set EXITCODE=%ERRORLEVEL%

if %EXITCODE% neq 0 (
    echo.
    echo 训练失败 exit=%EXITCODE%  请查看 train.log
    pause
    exit /b %EXITCODE%
)

echo.
echo 训练成功! 运行: python app_gradio.py
pause
