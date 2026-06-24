# Qwen3-MS LoRA 训练启动脚本 (RTX 3050 4GB / 低内存 Windows)
# 用法: 右键 -> 用 PowerShell 运行，或在项目目录执行 .\run_train.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== Qwen3-MS 训练 ===" -ForegroundColor Cyan
Write-Host "训练前建议:"
Write-Host "  1. 关闭浏览器、游戏等占内存程序"
Write-Host "  2. 虚拟内存(页面文件) 设为 16-32 GB 并重启 (见 README 或 train 脚本提示)"
Write-Host "  3. 另开终端运行: nvidia-smi -l 2  观察 GPU 是否被 python 占用"
Write-Host ""

$env:PYTHONUTF8 = "1"
$env:HTTP_PROXY = ""
$env:HTTPS_PROXY = ""
$env:ALL_PROXY = ""
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
# 跳过训练后推理测试，节省显存
$env:SKIP_INFER = "1"
# 首次调试可关闭验证集 eval，节省内存
$env:DO_EVAL = "0"

& ".\.venv\Scripts\python.exe" -u train_lora_inference.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n训练未成功完成 (exit $LASTEXITCODE)" -ForegroundColor Red
    Read-Host "按 Enter 退出"
    exit $LASTEXITCODE
}

Write-Host "`n训练成功! 运行: python app_gradio.py" -ForegroundColor Green
Read-Host "按 Enter 退出"
