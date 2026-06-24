#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-MS 医疗助手 Web 前端"""

import os
import sys

# 避免 Gradio/httpx 走失效代理 (127.0.0.1:7897) 导致启动失败
for _proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_proxy_key, None)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("NO_PROXY", "*")

import argparse
import inspect
import json
import socket
import time
import traceback
import webbrowser
from datetime import datetime
from unittest.mock import patch

import gradio as gr

from medical_assistant import (
    MedicalAssistant,
    MEDICAL_PROMPTS,
    MEDICAL_SCENARIOS,
    SAMPLE_QUESTIONS,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

SCENARIO_KEYS = list(MEDICAL_PROMPTS.keys())[:10]
CHAT_LABELS = [MEDICAL_SCENARIOS[str(i + 1)] for i in range(10)]
CHAT_MAP = {label: SCENARIO_KEYS[i] for i, label in enumerate(CHAT_LABELS)}

SCENARIO_SAMPLE_KEY = {
    "症状诊断": "diagnosis",
    "治疗方案": "treatment",
    "疾病预防": "prevention",
    "医学教育": "education",
}

DEFAULT_EXAMPLES = {
    "症状诊断": "我最近经常头痛，伴有恶心，可能是什么原因？",
    "治疗方案": "高血压患者应该如何控制血压？",
    "疾病预防": "如何预防心血管疾病？",
    "医学教育": "什么是高血压？",
    "紧急评估": "持续胸痛 20 分钟，呼吸急促，是否需急诊？",
    "营养指导": "糖尿病患者日常饮食有哪些注意事项？",
    "心理健康": "最近焦虑失眠，有哪些自我调节方法？",
    "儿科咨询": "3 岁孩子反复发烧 3 天，何时该就医？",
    "老年健康": "70 岁老人血压偏高，生活上有何建议？",
    "女性健康": "月经周期紊乱可能有哪些常见原因？",
}

COMMON_CITIES = [
    "北京", "上海", "广州", "深圳", "成都", "武汉", "重庆", "西安", "杭州", "南京",
]

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
.ms-header {
    background: linear-gradient(120deg, #0f766e 0%, #0891b2 55%, #2563eb 100%);
    border-radius: 16px;
    padding: 1.25rem 1.75rem;
    margin-bottom: 0.75rem;
    color: #fff;
    box-shadow: 0 8px 24px rgba(15, 118, 110, 0.25);
}
.ms-header h1 { color: #fff !important; font-size: 1.75rem !important; margin: 0 0 0.35rem 0 !important; }
.ms-header p { color: rgba(255,255,255,0.92) !important; margin: 0 !important; font-size: 0.95rem; }
.ms-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.8rem;
    margin-top: 0.6rem;
}
.ms-sidebar {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 0.85rem 1rem;
}
.ms-sidebar .label-wrap span { font-weight: 600; }
.ms-footer {
    text-align: center;
    opacity: 0.55;
    font-size: 0.78rem;
    margin-top: 0.5rem;
    padding-bottom: 0.25rem;
}
#ms-chatbot { min-height: 460px; }
.ms-input-row { align-items: stretch !important; gap: 0.5rem !important; }
.ms-hint { font-size: 0.85rem; opacity: 0.75; margin: 0.25rem 0 0.5rem 0; }
.tab-nav button { font-weight: 500 !important; }
"""

_assistant = None


def get_assistant(checkpoint: str) -> MedicalAssistant:
    global _assistant
    if _assistant is None:
        try:
            _assistant = MedicalAssistant(checkpoint)
            _assistant.load_model()
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}\n{traceback.format_exc()}") from e
    return _assistant


def model_status_text(checkpoint: str) -> str:
    if _assistant is not None:
        device = getattr(_assistant, "device", "unknown")
        return f"🟢 **模型已就绪** · 设备 `{device}`"
    return f"⏳ **等待加载** · `{checkpoint}`"


def _append_chat(history, user_text: str, bot_text: str):
    history = list(history or [])
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": bot_text})
    return history


def chat_turn(message, history, scenario_label, checkpoint):
    if not message or not str(message).strip():
        return history or [], ""
    assistant = get_assistant(checkpoint)
    scenario = CHAT_MAP.get(scenario_label, "diagnosis")
    t0 = time.time()
    try:
        reply = assistant.ask_question(message.strip(), scenario, max_tokens=512)
    except Exception as e:
        reply = f"**推理出错**\n\n{e}\n\n```\n{traceback.format_exc()}\n```"
    bot_text = f"{reply}\n\n---\n*响应耗时 {time.time() - t0:.1f}s*"
    return _append_chat(history, message.strip(), bot_text), ""


def clear_chat():
    return [], ""


def export_history(history):
    if not history:
        return None
    path = os.path.join(PROJECT_DIR, f"chat_export_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"messages": history}, f, ensure_ascii=False, indent=2)
    return path


def fill_example(scenario_label: str):
    key = SCENARIO_SAMPLE_KEY.get(scenario_label)
    if key and key in SAMPLE_QUESTIONS and SAMPLE_QUESTIONS[key]:
        return SAMPLE_QUESTIONS[key][0]
    return DEFAULT_EXAMPLES.get(scenario_label, "请描述您的症状或医学问题…")


def run_guidance(symptom, city, checkpoint):
    if not symptom or not symptom.strip():
        return "请输入症状描述。"
    try:
        with patch("builtins.input", return_value="n"):
            result = get_assistant(checkpoint).smart_guidance_enhanced(
                symptom.strip(), (city or "北京").strip()
            )
        return result or "导诊完成，但未返回结果。"
    except Exception as e:
        return f"导诊出错:\n{e}\n\n{traceback.format_exc()}"


def run_lab(checkpoint, bp_h, bp_l, glu, tg, tc, ur_m, ur_f):
    data = {}
    for k, v in [
        ("血压(高压)", bp_h), ("血压(低压)", bp_l), ("空腹血糖", glu),
        ("甘油三酯", tg), ("总胆固醇", tc), ("尿酸(男)", ur_m), ("尿酸(女)", ur_f),
    ]:
        if v is not None and str(v).strip():
            data[k] = str(v).strip()
    if not data:
        return "请至少填写一项指标。"
    return get_assistant(checkpoint).analyze_lab_data_enhanced(data)


def run_image(checkpoint, image_path, image_mode, user_note):
    user_note = (user_note or "").strip()
    path = None
    if image_path:
        path = image_path if isinstance(image_path, str) else getattr(image_path, "name", None)
        if path and not os.path.exists(path):
            return "图片无效。"
    if not path and not user_note:
        return "请上传图片，或在「补充说明」中粘贴报告/心电图文字。"
    t0 = time.time()
    try:
        result = get_assistant(checkpoint).analyze_medical_image(
            path, image_mode=image_mode or "auto", user_note=user_note or ""
        )
        elapsed = time.time() - t0
        if elapsed > 5 and not result.startswith("##"):
            result = f"{result}\n\n---\n*总耗时 {elapsed:.0f}s*"
        return result
    except Exception as e:
        return f"**解读失败**\n\n{e}\n\n```\n{traceback.format_exc()}\n```"


def save_text_report(content):
    if not content or not str(content).strip():
        return None
    path = os.path.join(PROJECT_DIR, f"report_{datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(content))
    return path


def _component_kwargs(cls, **extra):
    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in extra.items() if k in params}


def _make_chatbot():
    kwargs = {"label": "对话记录", "height": 520, "elem_id": "ms-chatbot"}
    params = inspect.signature(gr.Chatbot.__init__).parameters
    if "type" in params:
        kwargs["type"] = "messages"
    if "show_copy_button" in params:
        kwargs["show_copy_button"] = True
    if "render_markdown" in params:
        kwargs["render_markdown"] = True
    if "latex_delimiters" in params:
        kwargs["latex_delimiters"] = []
    if "placeholder" in params:
        kwargs["placeholder"] = "👋 您好，我是 Qwen3-MS 医疗助手。请描述症状或提出医学问题，我会尽力为您解答。"
    return gr.Chatbot(**kwargs)


def _btn_kwargs(variant="secondary", size="sm"):
    kwargs = {}
    params = inspect.signature(gr.Button.__init__).parameters
    if "variant" in params:
        kwargs["variant"] = variant
    if "size" in params:
        kwargs["size"] = size
    return kwargs


def _make_theme():
    try:
        font = gr.themes.GoogleFont("Noto Sans SC")
    except Exception:
        font = ["Microsoft YaHei", "PingFang SC", "ui-sans-serif", "system-ui"]
    try:
        return gr.themes.Soft(
            primary_hue="teal",
            secondary_hue="blue",
            neutral_hue="slate",
            font=font,
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
        )
    except Exception:
        return None


def build_ui(checkpoint: str):
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"模型目录不存在: {checkpoint}\n请先运行: python train_lora_inference.py"
        )

    theme = _make_theme()
    block_kwargs = {"title": "Qwen3-MS 医疗助手", "css": CUSTOM_CSS}
    if theme is not None:
        block_kwargs["theme"] = theme

    with gr.Blocks(**block_kwargs) as demo:
        gr.HTML(
            """
            <div class="ms-header">
              <h1>🏥 Qwen3-MS 智能医疗助手</h1>
              <p>本地大模型 · 医疗问答 · 智能导诊 · 体检解读 · 影像分析</p>
              <span class="ms-badge">⚠️ 仅供医学信息参考，不能替代执业医师诊断</span>
            </div>
            """
        )

        ckpt = gr.State(checkpoint)
        status_md = gr.Markdown(model_status_text(checkpoint))

        with gr.Tabs():
            # ── 智能问答 ──
            with gr.Tab("💬 智能问答", elem_classes=["tab-nav"]):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=260, elem_classes=["ms-sidebar"]):
                        gr.Markdown("### ⚙️ 咨询设置")
                        scenario = gr.Dropdown(
                            CHAT_LABELS,
                            value=CHAT_LABELS[0],
                            label="咨询场景",
                            info="不同场景会使用不同的专业角色提示",
                        )
                        gr.Markdown("**快捷示例**", elem_classes=["ms-hint"])
                        example_btn = gr.Button("填入示例问题", **_btn_kwargs("secondary", "sm"))
                        gr.Markdown("---")
                        with gr.Row():
                            clear_btn = gr.Button("清空", **_btn_kwargs("secondary", "sm"))
                            export_btn = gr.Button("导出", **_btn_kwargs("secondary", "sm"))
                        export_file = gr.File(label="下载导出", interactive=False)

                    with gr.Column(scale=3):
                        chatbot = _make_chatbot()
                        gr.Markdown(
                            "Enter 发送 · 思考过程默认折叠，点击可展开",
                            elem_classes=["ms-hint"],
                        )
                        with gr.Row(elem_classes=["ms-input-row"]):
                            msg = gr.Textbox(
                                label="输入",
                                lines=2,
                                placeholder="描述症状、用药或医学问题…",
                                show_label=False,
                                scale=8,
                                container=False,
                            )
                            send = gr.Button("发送", **_btn_kwargs("primary", "lg"))

            # ── 智能导诊 ──
            with gr.Tab("🧭 智能导诊"):
                gr.Markdown(
                    "根据症状描述推荐就诊科室与本地医院（支持多城市医院库）。"
                )
                with gr.Row():
                    g_sym = gr.Textbox(
                        label="症状描述",
                        lines=3,
                        placeholder="例如：持续头痛 3 天，伴有恶心、畏光…",
                        scale=2,
                    )
                    with gr.Column(scale=1):
                        g_city = gr.Dropdown(
                            **_component_kwargs(
                                gr.Dropdown,
                                choices=COMMON_CITIES,
                                value="北京",
                                label="所在城市",
                                allow_custom_value=True,
                            )
                        )
                        g_btn = gr.Button("开始导诊", **_btn_kwargs("primary", "lg"))
                g_out = gr.Textbox(
                    **_component_kwargs(
                        gr.Textbox,
                        label="导诊报告",
                        lines=16,
                        max_lines=30,
                        show_copy_button=True,
                    )
                )

            # ── 体检分析 ──
            with gr.Tab("📊 体检分析"):
                gr.Markdown(
                    "填写体检报告中的数值，系统将对照参考范围给出初步解读。"
                    " *留空项会自动跳过。*"
                )
                with gr.Row():
                    l_bh = gr.Number(label="收缩压 (mmHg)", value=None, minimum=0)
                    l_bl = gr.Number(label="舒张压 (mmHg)", value=None, minimum=0)
                    l_g = gr.Number(label="空腹血糖 (mmol/L)", value=None, minimum=0)
                with gr.Row():
                    l_tg = gr.Number(label="甘油三酯 (mmol/L)", value=None, minimum=0)
                    l_tc = gr.Number(label="总胆固醇 (mmol/L)", value=None, minimum=0)
                    l_um = gr.Number(label="尿酸-男 (μmol/L)", value=None, minimum=0)
                with gr.Row():
                    l_uf = gr.Number(label="尿酸-女 (μmol/L)", value=None, minimum=0)
                    l_btn = gr.Button("分析指标", **_btn_kwargs("primary", "lg"))
                l_out = gr.Textbox(
                    **_component_kwargs(
                        gr.Textbox,
                        label="分析报告",
                        lines=14,
                        max_lines=28,
                        show_copy_button=True,
                    )
                )

            # ── 影像解读 ──
            with gr.Tab("🩺 影像解读"):
                gr.Markdown(
                    "**体检/检验单**：选 **「文字报告」** 上传截图 → OCR 解读  \n"
                    "**心电图波形图**：不能看曲线 → 在 **「补充说明」** 粘贴诊断文字后再点解读"
                )
                with gr.Row():
                    img_in = gr.Image(label="上传图片", type="filepath", height=280)
                    with gr.Column():
                        img_mode = gr.Radio(
                            ["文字报告", "心电图波形", "自动识别"],
                            value="文字报告",
                            label="图片类型",
                        )
                        img_note = gr.Textbox(
                            label="补充说明（推荐）",
                            lines=3,
                            placeholder="粘贴报告/心电图结论文字，例如：窦性心律 HR72，ST段轻度压低…\n有文字时可不上传图片，仅填此项也可解读。",
                        )
                        i_btn = gr.Button("开始解读", **_btn_kwargs("primary", "lg"))
                        with gr.Row():
                            i_dl_btn = gr.Button("下载报告", **_btn_kwargs("secondary", "sm"))
                        i_dl_file = gr.File(label="报告文件", interactive=False)
                i_out = gr.Textbox(
                    **_component_kwargs(
                        gr.Textbox,
                        label="AI 解读报告",
                        lines=22,
                        max_lines=60,
                        show_copy_button=True,
                    )
                )

        gr.Markdown(
            f'<div class="ms-footer">Qwen3-MS · 模型路径 `{checkpoint}` · 本地私有化部署</div>',
            elem_classes=["ms-footer"],
        )

        # 事件绑定
        chat_inputs = [msg, chatbot, scenario, ckpt]
        chat_outputs = [chatbot, msg]
        click_kwargs = {}
        if "show_progress" in inspect.signature(gr.Button.click).parameters:
            click_kwargs["show_progress"] = "full"

        send.click(chat_turn, chat_inputs, chat_outputs, **click_kwargs)
        msg.submit(chat_turn, chat_inputs, chat_outputs, **click_kwargs)
        clear_btn.click(clear_chat, outputs=chat_outputs)
        export_btn.click(export_history, chatbot, export_file)
        example_btn.click(fill_example, scenario, msg)
        g_btn.click(run_guidance, [g_sym, g_city, ckpt], g_out, **click_kwargs)
        l_btn.click(run_lab, [ckpt, l_bh, l_bl, l_g, l_tg, l_tc, l_um, l_uf], l_out)
        i_btn.click(run_image, [ckpt, img_in, img_mode, img_note], i_out, **click_kwargs)
        i_dl_btn.click(save_text_report, i_out, i_dl_file)

    return demo


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def _pick_port(host: str, start: int, count: int = 11) -> int:
    for port in range(start, start + count):
        if not _port_in_use(host, port):
            return port
    raise OSError(
        f"端口 {start}-{start + count - 1} 均被占用。\n"
        "请先关闭旧的 run_app 窗口，或执行: taskkill /F /IM python.exe"
    )


def _resolve_checkpoint(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _launch_demo(demo, host: str, port: int):
    params = inspect.signature(demo.launch).parameters
    last_err = None

    for attempt in range(port, port + 11):
        if _port_in_use(host, attempt):
            print(f"[app] 端口 {attempt} 已被占用，跳过", flush=True)
            continue

        url = f"http://{host}:{attempt}"
        print(f"\n>>> 请在浏览器打开: {url} <<<\n", flush=True)

        kwargs = {
            "server_name": host,
            "server_port": attempt,
            "share": False,
        }
        if "show_api" in params:
            kwargs["show_api"] = False
        if "inbrowser" in params:
            kwargs["inbrowser"] = True
        elif os.getenv("OPEN_BROWSER", "1") == "1":
            webbrowser.open(url)

        try:
            demo.launch(**kwargs)
            return
        except OSError as e:
            last_err = e
            if "empty port" in str(e).lower() or "cannot find empty port" in str(e).lower():
                print(f"[app] 端口 {attempt} 启动失败，尝试下一个...", flush=True)
                continue
            raise

    raise last_err or OSError(
        f"无法启动 Web 服务（端口 {port}-{port + 10}）。\n"
        "请关闭旧的黑窗口后重试，或执行: taskkill /F /IM python.exe"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--checkpoint", default="./final_model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    os.chdir(PROJECT_DIR)
    checkpoint = _resolve_checkpoint(args.checkpoint)
    host = args.host

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"模型目录不存在: {checkpoint}\n请先运行: python train_lora_inference.py"
        )

    if os.getenv("PRELOAD_MODEL", "1") == "1":
        print("[app] 预加载模型（首次约 15-30 秒）...", flush=True)
        try:
            get_assistant(checkpoint)
            print("[app] 模型预加载完成", flush=True)
        except Exception as e:
            print(f"[app] 模型预加载失败: {e}", flush=True)
            print(traceback.format_exc(), flush=True)
    _launch_demo(build_ui(checkpoint), host, args.port)


if __name__ == "__main__":
    main()
