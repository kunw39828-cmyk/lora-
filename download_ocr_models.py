#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OCR 一键安装：百度源下载 PP-OCRv5 + 安装 paddlepaddle 运行库。"""

import os
import subprocess
import sys
import tarfile
import urllib.request

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OCR_DIR = os.path.join(PROJECT_DIR, "models", "ocr")
PIP_INI = os.path.join(PROJECT_DIR, "pip_no_proxy.ini")
VENV_PY = os.path.join(PROJECT_DIR, ".venv", "Scripts", "python.exe")

PADDLE_MODELS = {
    "PP-OCRv5_mobile_det_infer.tar": (
        "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/"
        "paddle3.0.0/PP-OCRv5_mobile_det_infer.tar"
    ),
    "PP-OCRv5_mobile_rec_infer.tar": (
        "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/"
        "paddle3.0.0/PP-OCRv5_mobile_rec_infer.tar"
    ),
}


def disable_proxies():
    for key in list(os.environ.keys()):
        if "proxy" in key.lower():
            os.environ.pop(key, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["PIP_CONFIG_FILE"] = PIP_INI
    urllib.request.getproxies = lambda: {}


def paddle_models_ok() -> bool:
    for name in ("PP-OCRv5_mobile_det_infer", "PP-OCRv5_mobile_rec_infer"):
        if not os.path.isfile(os.path.join(OCR_DIR, name, "inference.pdiparams")):
            return False
    return True


def paddle_runtime_ok() -> bool:
    try:
        import torch

        _ = torch.__version__
        import paddle  # noqa: F401

        return True
    except ImportError:
        return False


def _download(url: str, dest: str, timeout: int = 300) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        chunk = 256 * 1024
        with open(dest, "wb") as f:
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                f.write(data)
                done += len(data)
                if total > 0:
                    print(f"\r  {done * 100 // total:3d}% ({done // 1024 // 1024} MB)", end="", flush=True)
        print(flush=True)


def extract_tar(tar_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        try:
            tf.extractall(out_dir, filter="data")
        except TypeError:
            tf.extractall(out_dir)
    os.remove(tar_path)


def install_paddle_models() -> bool:
    os.makedirs(OCR_DIR, exist_ok=True)
    ok = True
    for tar_name, url in PADDLE_MODELS.items():
        folder = tar_name.replace(".tar", "")
        if os.path.isfile(os.path.join(OCR_DIR, folder, "inference.pdiparams")):
            print(f"  OK {folder} exists")
            continue
        tar_path = os.path.join(OCR_DIR, tar_name)
        print(f"  >> {tar_name} (Baidu CDN) ...")
        try:
            _download(url, tar_path)
            extract_tar(tar_path, OCR_DIR)
            print(f"  OK {folder}")
        except Exception as e:
            print(f"  FAIL {tar_name}: {e}")
            ok = False
    return ok and paddle_models_ok()


def install_paddle_runtime() -> bool:
    if paddle_runtime_ok():
        print("  OK paddlepaddle already installed")
        return True
    py = VENV_PY if os.path.isfile(VENV_PY) else sys.executable
    print("  >> installing paddlepaddle (CPU, ~200MB) ...")
    cmds = [
        [
            py, "-m", "pip", "install", "paddlepaddle",
            "-i", "https://www.paddlepaddle.org.cn/packages/stable/cpu/",
            "--trusted-host", "www.paddlepaddle.org.cn",
        ],
        [
            py, "-m", "pip", "install", "paddlepaddle",
            "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
        ],
    ]
    env = os.environ.copy()
    env["PIP_CONFIG_FILE"] = PIP_INI
    for cmd in cmds:
        print("     ", " ".join(cmd[2:6]), "...")
        r = subprocess.run(cmd, env=env, cwd=PROJECT_DIR)
        if r.returncode == 0 and paddle_runtime_ok():
            print("  OK paddlepaddle installed")
            return True
    print("  FAIL paddlepaddle install")
    print("  Manual: close proxy, then run:")
    print(f"    {py} -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/")
    return False


def test_paddle_ocr() -> bool:
    try:
        disable_proxies()
        import torch

        _ = torch.__version__
        from paddleocr import PaddleOCR

        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_detection_model_dir=os.path.join(OCR_DIR, "PP-OCRv5_mobile_det_infer"),
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            text_recognition_model_dir=os.path.join(OCR_DIR, "PP-OCRv5_mobile_rec_infer"),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        _ = ocr
        print("[test] PaddleOCR load OK")
        return True
    except Exception as e:
        print(f"[test] PaddleOCR load FAIL: {e}")
        return False


def main():
    disable_proxies()

    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        print("Paddle models:", "OK" if paddle_models_ok() else "NOT installed")
        print("Paddle runtime:", "OK" if paddle_runtime_ok() else "NOT installed")
        print("Dir:", OCR_DIR)
        if paddle_models_ok() and paddle_runtime_ok():
            test_paddle_ocr()
        sys.exit(0 if paddle_models_ok() and paddle_runtime_ok() else 1)

    print("=" * 52)
    print("  OCR setup (Paddle PP-OCRv5 + paddlepaddle)")
    print("=" * 52)
    print("Close Clash/V2Ray completely, then continue.")
    print(f"Models -> {OCR_DIR}\n")

    if not install_paddle_models():
        sys.exit(1)

    if not install_paddle_runtime():
        sys.exit(1)

    if not test_paddle_ocr():
        sys.exit(1)

    print("\n" + "=" * 52)
    print("  DONE - OCR is ready")
    print("=" * 52)
    print("Run: run_app.cmd -> Image tab -> Text report")


if __name__ == "__main__":
    main()
