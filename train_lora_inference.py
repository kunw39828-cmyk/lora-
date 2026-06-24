import os
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import gc
import traceback
import warnings
from datetime import datetime
from typing import Optional, TextIO

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROMPT = "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。"


class _TeeStream:
    """同时输出到控制台和日志文件。"""

    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_logging(log_path: str = "train.log") -> TextIO:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write(f"\n{'=' * 60}\n")
    log_file.write(f"[train] 训练会话开始 {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    log_file.write(f"{'=' * 60}\n")
    log_file.flush()
    sys.stdout = _TeeStream(sys.__stdout__, log_file)
    sys.stderr = _TeeStream(sys.__stderr__, log_file)
    print(f"[train] 日志文件: {os.path.abspath(log_path)}", flush=True)
    return log_file


def find_latest_checkpoint(output_dir: str) -> tuple[Optional[str], int]:
    if not os.path.isdir(output_dir):
        return None, 0
    best_step = 0
    best_path = None
    for name in os.listdir(output_dir):
        if not name.startswith("checkpoint-"):
            continue
        try:
            step = int(name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        path = os.path.join(output_dir, name)
        if step > best_step and os.path.isfile(os.path.join(path, "adapter_config.json")):
            best_step = step
            best_path = path
    return best_path, best_step


def check_system_memory(min_free_gb: float = 3.0) -> None:
    try:
        import psutil
    except ImportError:
        return

    vm = psutil.virtual_memory()
    free_gb = vm.available / (1024**3)
    total_gb = vm.total / (1024**3)
    print(f"[train] 系统内存: 总计 {total_gb:.1f} GB, 当前可用 {free_gb:.1f} GB", flush=True)

    if free_gb < min_free_gb:
        print(
            f"[train] 警告: 可用内存不足 {min_free_gb:.0f} GB。\n"
            "       请关闭浏览器/抖音等占内存程序后再试。",
            flush=True,
        )


def resolve_model_dir(cache_dir: str = "./models") -> str:
    """优先使用已下载的本地模型，避免 ModelScope 网络/代理问题。"""
    candidates = [
        os.path.join(cache_dir, "Qwen", "Qwen3-0___6B"),
        os.path.join(cache_dir, "Qwen", "Qwen3-0.6B"),
    ]
    for path in candidates:
        if find_safetensors(path):
            print(f"[train] 使用本地模型: {path}", flush=True)
            return path

    print("[train] 本地未找到模型，尝试从 ModelScope 下载...", flush=True)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(key, None)
    from modelscope import snapshot_download
    return snapshot_download("Qwen/Qwen3-0.6B", cache_dir=cache_dir)


def find_safetensors(model_dir: str) -> Optional[str]:
    direct = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(direct):
        return direct
    for root, _, files in os.walk(model_dir):
        if "model.safetensors" in files:
            return os.path.join(root, "model.safetensors")
    return None


def load_model_and_tokenizer(model_dir: str, use_gpu: bool, resume_adapter: Optional[str] = None):
    import torch
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if use_gpu else torch.float32
    safetensors_path = find_safetensors(model_dir)

    if use_gpu and safetensors_path:
        print("[train] safetensors 直载 GPU (省内存)...", flush=True)
        config = AutoConfig.from_pretrained(model_dir)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config)
        state_dict = load_file(safetensors_path, device="cuda")
        model.load_state_dict(state_dict, assign=True)
        del state_dict
        gc.collect()
        model = model.to(dtype=dtype)
    else:
        print(f"[train] CPU 加载基础模型 (dtype={dtype})...", flush=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
        except OSError as e:
            if getattr(e, "errno", None) == 1455 or "页面文件" in str(e):
                print(
                    "\n[train] 错误: Windows 页面文件太小 (os error 1455)。\n"
                    "       请增大虚拟内存至 16-32 GB 并重启。",
                    flush=True,
                )
            raise
        if use_gpu:
            gc.collect()
            torch.cuda.empty_cache()
            model = model.to("cuda")

    model = get_peft_model(
        model,
        LoraConfig(r=2, lora_alpha=8, target_modules=["q_proj"], task_type="CAUSAL_LM"),
    )
    if resume_adapter and os.path.isfile(os.path.join(resume_adapter, "adapter_config.json")):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        print(f"[train] 从 checkpoint 恢复: {resume_adapter}", flush=True)
        adapter_file = os.path.join(resume_adapter, "adapter_model.safetensors")
        if os.path.isfile(adapter_file):
            state = load_file(adapter_file, device=str(model.device) if use_gpu else "cpu")
            set_peft_model_state_dict(model, state)
        else:
            print("[train] 警告: checkpoint 无 adapter 权重，从头训练", flush=True)
    if use_gpu:
        model.config.use_cache = False

    model.print_trainable_parameters()
    print("[train] 模型就绪", flush=True)
    return model, tokenizer


def dataset_jsonl_transfer(origin_path, new_path):
    with open(origin_path, "r", encoding="utf-8") as f_in, open(new_path, "w", encoding="utf-8") as f_out:
        for line in f_in:
            data = json.loads(line)
            row = {
                "instruction": PROMPT,
                "input": data["question"],
                "output": f"{data['think']} \n {data['answer']}",
            }
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")


def encode_example(example, tokenizer, max_length: int):
    instruction = tokenizer(
        f"<|im_start|>system\n{PROMPT}\n<|im_start|>user\n{example['input']}\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [-100]

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        attention_mask = attention_mask[:max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class JsonlTrainDataset:
    """纯 Python 数据集，不依赖 pyarrow / pandas。"""

    def __init__(self, jsonl_path: str, tokenizer, max_length: int):
        cache_path = f"{jsonl_path}.tok{max_length}.json"
        if os.path.isfile(cache_path):
            print(f"[train] 读取预处理缓存: {cache_path}", flush=True)
            with open(cache_path, "r", encoding="utf-8") as f:
                self.items = json.load(f)
            print(f"[train] 缓存加载完成 {len(self.items)} 条", flush=True)
            return

        print(f"[train] 正在 tokenize（2166 条约需 3-8 分钟，请耐心等待）...", flush=True)
        raw_rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                raw_rows.append(json.loads(line))

        self.items = []
        total = len(raw_rows)
        for i, row in enumerate(raw_rows, start=1):
            self.items.append(encode_example(row, tokenizer, max_length))
            if i == 1 or i % 100 == 0 or i == total:
                print(f"[train] 预处理进度 {i}/{total} ({100 * i // total}%)", flush=True)

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(self.items, f)
        print(f"[train] 已加载 {len(self.items)} 条样本，缓存已保存: {cache_path}", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def run_training_loop(
    model,
    train_dataset,
    tokenizer,
    use_gpu: bool,
    output_dir: str,
    start_step: int = 0,
):
    """自定义训练循环，避免 transformers.Trainer 强依赖 pyarrow。"""
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForSeq2Seq, get_linear_schedule_with_warmup

    device = torch.device("cuda" if use_gpu else "cpu")
    model.train()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
    loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collator)

    grad_accum = 8 if use_gpu else 2
    num_epochs = 2
    learning_rate = 2e-5 if use_gpu else 1e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = max(1, (len(loader) * num_epochs) // grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(50, total_steps // 10), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda") if use_gpu else None

    os.makedirs(output_dir, exist_ok=True)
    global_step = start_step
    steps_per_epoch = max(1, len(loader) // grad_accum)
    start_epoch = start_step // steps_per_epoch if start_step else 0

    if start_step:
        print(f"[train] 续训: 从 step {start_step}/{total_steps} 继续", flush=True)

    for epoch in range(start_epoch, num_epochs):
        print(f"[train] Epoch {epoch + 1}/{num_epochs}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        skip_micro = (start_step - start_epoch * steps_per_epoch) * grad_accum if epoch == start_epoch and start_step else 0
        for step, batch in enumerate(loader):
            if skip_micro > 0:
                skip_micro -= 1
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_gpu):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum

            if use_gpu:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                if use_gpu:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % 5 == 0 or global_step % 10 == 0:
                    print(
                        f"[train] step {global_step}/{total_steps} loss={loss.item() * grad_accum:.4f}",
                        flush=True,
                    )
                if global_step % 100 == 0:
                    ckpt = os.path.join(output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(ckpt)
                    tokenizer.save_pretrained(ckpt)
                    print(f"[train] 已保存 checkpoint: {ckpt}", flush=True)

    return model


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    log_path = os.getenv("TRAIN_LOG", "train.log")
    setup_logging(log_path)

    print("[train] 脚本启动...", flush=True)
    check_system_memory()

    force_cpu = os.getenv("FORCE_CPU", "0") == "1"
    use_gpu = torch.cuda.is_available() and not force_cpu
    device = torch.device("cuda" if use_gpu else "cpu")
    max_length = 128 if use_gpu else 256
    run_inference = os.getenv("SKIP_INFER", "1") != "1"
    output_dir = "./output/Qwen3-0.6B"

    if use_gpu:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[train] 使用 GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"[train] 显存: {vram_gb:.1f} GB, MAX_LENGTH={max_length}", flush=True)
    else:
        reason = "FORCE_CPU=1" if force_cpu else "未检测到 CUDA"
        print(f"[train] 使用 CPU 训练 ({reason})", flush=True)

    use_swanlab = os.getenv("USE_SWANLAB", "0") == "1"
    if use_swanlab:
        import swanlab
        swanlab.login(api_key=os.getenv("SWANLAB_API_KEY", ""))
        swanlab.init(
            project="medical-qwen-lora",
            config={"model": "Qwen/Qwen3-0.6B", "prompt": PROMPT, "data_max_length": max_length},
        )

    print("[train] 加载基础模型...", flush=True)
    model_dir = resolve_model_dir("./models")

    resume_ckpt, resume_step = find_latest_checkpoint(output_dir)
    if resume_ckpt and os.getenv("RESUME", "1") == "1":
        print(f"[train] 发现 checkpoint step={resume_step}", flush=True)
    else:
        resume_ckpt, resume_step = None, 0

    model, tokenizer = load_model_and_tokenizer(model_dir, use_gpu, resume_ckpt)

    train_jsonl_new_path = "train_format.jsonl"
    test_jsonl_new_path = "val_format.jsonl"
    if not os.path.exists(train_jsonl_new_path):
        dataset_jsonl_transfer("train.jsonl", train_jsonl_new_path)
    if not os.path.exists(test_jsonl_new_path):
        dataset_jsonl_transfer("val.jsonl", test_jsonl_new_path)

    print("[train] 预处理训练集...", flush=True)
    train_dataset = JsonlTrainDataset(train_jsonl_new_path, tokenizer, max_length)

    print("[train] 开始训练... (nvidia-smi 应能看到 python 占用显存)", flush=True)
    run_training_loop(
        model, train_dataset, tokenizer, use_gpu, output_dir, start_step=resume_step
    )

    model.save_pretrained("./final_model")
    tokenizer.save_pretrained("./final_model")
    print("[train] 训练完成！模型已保存到 ./final_model", flush=True)

    if run_inference:
        infer_dtype = torch.float16 if use_gpu else torch.float32
        infer_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=infer_dtype, low_cpu_mem_usage=True)
        infer_model = PeftModel.from_pretrained(infer_model, "./final_model")
        if use_gpu:
            infer_model = infer_model.to(device)

        messages = [
            {"role": "system", "content": PROMPT},
            {
                "role": "user",
                "content": "医生，我最近被诊断为糖尿病，听说碳水化合物的选择很重要，我应该选择什么样的碳水化合物呢？",
            },
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(next(infer_model.parameters()).device)
        generated_ids = infer_model.generate(model_inputs.input_ids, max_new_tokens=256)
        answer = tokenizer.decode(generated_ids[0][model_inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print("\n推理测试回答:\n", answer)

    if use_swanlab:
        swanlab.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[train] 训练失败，错误详情:", flush=True)
        traceback.print_exc()
        sys.exit(1)
