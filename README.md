# lora- / Qwen3-MS

基于 **Qwen3-0.6B + LoRA** 的本地医疗智能助手：多场景问答、智能导诊、体检分析、文字报告 OCR 解读。

> 仓库：https://github.com/kunw39828-cmyk/lora-

---

## 项目概述

**Qwen3-MS** 在 Qwen3-0.6B 上进行医疗领域 LoRA 微调，提供：

- **Gradio Web 界面**（`run_app.cmd`）
- **10+ 医疗咨询场景**（诊断、用药、预防、急诊等）
- **智能导诊**（症状 → 科室 → 医院）
- **体检指标分析**（血压、血糖、血脂、尿酸等）
- **文字报告 OCR + AI 解读**（PaddleOCR，国内源下载）

> **说明**：本模型为**文字大模型**，不能直接「看」心电图波形或 CT/MRI 片子；心电图请在界面中**粘贴诊断文字**后解读。

---

## 技术栈

| 组件 | 说明 |
|------|------|
| 基座模型 | Qwen3-0.6B |
| 微调 | LoRA（r=2，target: q_proj） |
| 推理 | Transformers + PEFT + PyTorch |
| Web UI | Gradio |
| OCR | PaddleOCR PP-OCRv5（本地模型） |
| 模型下载 | ModelScope |

---

## 硬件建议

| 场景 | 显存/内存 |
|------|-----------|
| LoRA 训练 | 4GB 显存可跑（需调小 batch / 序列长度） |
| 推理 | **4GB 显存**（RTX 3050 等笔记本显卡可用） |
| 仅 CPU | 可运行，速度较慢 |

---

## 项目结构

```
.
├── app_gradio.py           # Gradio Web 前端
├── medical_assistant.py    # 医疗助手核心（推理 / 导诊 / OCR）
├── train_lora_inference.py # LoRA 训练脚本
├── download_model.py       # 下载 Qwen3-0.6B 基座
├── download_ocr_models.py  # 下载 OCR 模型（百度源）
├── run_app.cmd             # 一键启动 Web
├── run_train.cmd           # 一键训练
├── download_ocr.cmd        # 一键安装 OCR
├── requirements.txt
├── train_format.jsonl      # 训练数据（2166 条）
├── val_format.jsonl
├── final_model/            # LoRA 权重（训练后生成，未上传 Git）
└── models/                 # 基座 + OCR 模型（需本地下载，未上传 Git）
```

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/kunw39828-cmyk/lora-.git
cd lora-
```

### 2. 创建环境并安装依赖

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 下载基座模型

```cmd
python download_model.py
```

模型保存至 `models/Qwen/Qwen3-0___6B/`。

### 4. 训练 LoRA（可选，已有 `final_model` 可跳过）

```cmd
run_train.cmd
```

训练完成后权重在 `final_model/`。

### 5. 安装 OCR（文字报告识图需要）

```cmd
download_ocr.cmd
```

> 请先**完全退出 Clash/V2Ray** 等代理，否则会下载失败。

### 6. 启动 Web 界面

```cmd
run_app.cmd
```

浏览器打开终端打印的地址（默认 `http://127.0.0.1:7860`）。

---

## 功能使用

### 智能问答

Web 界面 **「智能问答」** Tab：选择场景 → 输入问题 → 发送。

模型输出会拆分 **思考过程**（可折叠）与 **正式回答**。

### 智能导诊

**「智能导诊」** Tab：输入症状与城市 → 推荐科室与医院。

### 体检分析

**「体检分析」** Tab：填写血压、血糖、血脂、尿酸等 → 对照参考范围解读。

### 影像解读

| 图片类型 | 用法 |
|----------|------|
| **文字报告**（检验单、带字报告页） | 选「文字报告」→ 上传截图 → OCR 解读 |
| **心电图波形图** | 不能读曲线 → 在 **「补充说明」** 粘贴诊断文字后解读 |
| **无 OCR** | 直接在「智能问答」粘贴报告文字 |

---

## 命令行

```cmd
# 单次问答
python medical_assistant.py -q "我最近头痛恶心，可能什么原因？" -s diagnosis

# 指定 LoRA 权重
python medical_assistant.py -c ./final_model

# Web 界面
python app_gradio.py -c ./final_model
```

---

## 训练配置摘要

| 参数 | 典型值 |
|------|--------|
| 样本数 | 2166 |
| Epoch | 2 |
| LoRA r | 2 |
| MAX_LENGTH | 128 |
| 梯度累积 | 8 |

训练日志：`train.log`

---

## 常见问题

**Q: OCR 卡在 Downloading model？**  
A: 关闭代理，运行 `download_ocr.cmd` 单独安装；心电图波形无需 OCR，粘贴文字即可。

**Q: 不能看心电图波形？**  
A: 文字模型无法分析波形图像，请粘贴 HR/PR/QRS/诊断结论等文字。

**Q: Git push 失败 127.0.0.1:7897？**  
A: 退出代理软件后再 push。

**Q: 仓库里没有 models/ 和 final_model/？**  
A: 体积过大未上传，需本地 `download_model.py` 训练或自行放置权重。

---

## 重要声明

- 本助手输出仅供**医学信息参考**，**不能替代**执业医师诊断与处方。
- 紧急情况请立即就医或拨打急救电话。
- 模型可能存在错误或过时的医学知识，请结合专业意见使用。

---

## 相关链接

- [Qwen3-0.6B @ ModelScope](https://modelscope.cn/models/Qwen/Qwen3-0.6B)
- [训练数据来源 delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data)

---

*本地私有化部署 · 数据不出本机 · 适合学习与演示*
