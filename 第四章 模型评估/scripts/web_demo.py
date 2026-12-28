"""运行 python scripts/web_demo.py，在本机对比 Qwen3.5-2B 微调前后的文本回答。"""

import argparse
import json
import sys
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from html import escape
from pathlib import Path
from threading import Lock

if not __package__:
    # Streamlit 会在每次交互时重新执行脚本。
    chapter_dir = str(Path(__file__).resolve().parents[1])
    if chapter_dir not in sys.path:
        sys.path.insert(0, chapter_dir)

import streamlit as st
import torch
from transformers import TextIteratorStreamer

from utils.lora_utils import (
    ADAPTER_DIR,
    DEMO_CONFIG,
    MERGED_DIR,
    MODEL_DIR,
    check_adapter,
    load_adapter,
    load_base,
    load_tokenizer,
    select_device,
    select_dtype,
    stop_ids,
    weight_files,
)
from utils.sft_data import prompt_ids

BASE, LORA, COMPARE, MERGED = "原始模型", "LoRA 微调", "微调前后对比", "合并模型"
MODES = [BASE, LORA, COMPARE, MERGED]
MARK = '<path fill="#d44425" d="M1 6 16 1l15 5-15 6zM1 11l15 6 15-6v5l-15 6-15-6zM1 21l15 6 15-6v5l-15 6-15-6z"/>'
ICON = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">{MARK}</svg>'


def svg_image(svg):
    encoded = b64encode(svg.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{encoded}">'


def welcome(mode, demo):
    # 两组曲线共用左侧起点，代表底座与挂载 LoRA 后的两条生成路径。
    paths = []
    for i in range(12):
        paths.append(
            f'<path stroke="#776c5c" d="M6 60 C98 {60 - i * 8} 142 {112 - i * 2} 298 {38 + i * 3}"/>'
        )
        paths.append(
            f'<path stroke="#ce4121" d="M6 60 C130 {60 + i * 6} 153 {-46 + i * 4} 298 {53 + i * 3}"/>'
        )
    waves = svg_image(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 304 108" '
        'fill="none" stroke-width=".85">' + "".join(paths) + "</svg>"
    )
    title = "同一个问题，两种回答" if mode == COMPARE else "与 Qwen3.5-2B 对话"
    hint = {
        COMPARE: "每次单独提问，比较原始模型和 LoRA 的回答。",
        BASE: "训练完成后，切换到「微调前后对比」查看差异。",
    }.get(mode, "试试训练集以外的问题，看看模型能否举一反三。")
    if demo:
        title = "对比微调前后的回答" if mode == COMPARE else f"{escape(demo.get('name', '问答'))}助手"
        hint = (
            "对照同一问题在微调前后的回答，每次独立提问。"
            if mode == COMPARE
            else "选择下方示例，或提出一个训练集以外的问题。"
        )
    st.html(f'<div class="intro">{waves}<h1>{title}</h1><p>{hint}</p></div>')
    examples = [
        ("解释 LoRA", "请用一个生活中的例子解释 LoRA 微调。"),
        ("改写句子", "把「请尽快回复」改写成三种不同语气，分别标注语气。"),
        ("提取信息", "从「小林下周三下午在杭州开会」提取人物、时间、地点，只输出 JSON。"),
    ]
    with st.container(horizontal=True, horizontal_alignment="center", key="examples"):
        for label, text in demo.get("examples", examples):
            st.button(label, on_click=st.session_state.update, kwargs={"question": text})


@st.cache_resource(show_spinner=False, max_entries=1)
def load_chat(folder, adapter, device):
    tokenizer = load_tokenizer(folder)
    model = load_base(folder, select_dtype(device))
    if adapter:
        model = load_adapter(model, adapter)
    return model.to(device).eval(), tokenizer, Lock()


def stream_reply(chat, messages, max_tokens, temperature, disable_lora=False):
    model, tokenizer, lock = chat
    ids = prompt_ids(tokenizer, messages)
    limit = min(4096, model.config.text_config.max_position_embeddings - max_tokens)
    if len(ids) > limit:
        raise ValueError(f"当前输入有 {len(ids)} 个词元，超过 {limit}。请缩短问题或减少历史轮数。")
    input_ids = torch.tensor([ids], device=model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    options = dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        streamer=streamer,
        max_new_tokens=max_tokens,
        use_cache=True,
        do_sample=temperature > 0,
        eos_token_id=stop_ids(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
    )
    if temperature > 0:
        options.update(temperature=temperature, top_p=0.9)

    # 对比时共用一份底座。串行执行，避免另一个会话在临时关闭适配器时读到错误的模型。
    with lock, model.disable_adapter() if disable_lora else nullcontext():
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(model.generate, **options)
            # 后台生成异常也要通知前台停止等待。
            task.add_done_callback(lambda result: streamer.end() if result.exception() else None)
            yield from streamer
            task.result()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="本地原始模型")
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR, help="LoRA 适配器")
    parser.add_argument("--merged-dir", type=Path, default=MERGED_DIR, help="本地合并模型")
    parser.add_argument(
        "--demo-config", type=Path, default=DEMO_CONFIG, help="可选的本地演示标题、提示词及示例问题"
    )
    parser.add_argument("--device", default="auto", help="auto、cuda、mps 或 cpu")
    parser.add_argument("--port", type=int, default=8503, help="用 python 直接启动时的本机端口，默认 8503")
    return parser.parse_args()


def reset():
    st.session_state.turns = []


def switch_mode():
    reset()
    load_chat.clear()  # 切换时先释放上一份权重，避免同时驻留两个 2B 模型。


def answer_slots(mode):
    if mode == COMPARE:
        for column, label in zip(st.columns(2, gap="medium"), (BASE, LORA), strict=True):
            with column:
                st.markdown(f"**{label}**")
                yield st.empty()
    else:
        with st.chat_message("assistant", avatar=ICON):
            yield st.empty()


def main(args):
    config_path = getattr(args, "demo_config", None)
    demo = (
        json.loads(config_path.read_text(encoding="utf-8")) if config_path and config_path.is_file() else {}
    )
    st.set_page_config(page_title=demo.get("name", "LoRA 微调") + " · 模型实验室", page_icon=ICON)
    st.html(Path(__file__).with_suffix(".css"))
    device = select_device(args.device)
    turns = st.session_state.setdefault("turns", [])
    default = BASE
    if (args.adapter_dir / "adapter_model.safetensors").is_file():
        default = COMPARE
    elif (args.merged_dir / "config.json").is_file():
        default = MERGED

    with st.sidebar:
        st.html(f'<div class="lab">{svg_image(ICON)}模型实验室</div>')
        mode = st.radio("使用模式", MODES, index=MODES.index(default), on_change=switch_mode, key="mode")
    with st.sidebar:
        st.divider()
        st.markdown("**生成设置**")
        max_tokens = st.slider("最多生成词元数", 32, 1024, 256, step=32)
        temperature = st.slider(
            "采样温度", 0.0, 1.2, 0.0, 0.1, help="设为 0 时，每次选概率最高的词元，便于比较。"
        )
        rounds = 0 if mode == COMPARE else st.slider("保留历史轮数", 0, 6, 2)
        system = st.text_area(
            "系统提示词",
            value=demo.get("system", ""),
            placeholder="可选，例如「用一句话回答」",
            on_change=reset,
        ).strip()
        st.button("新对话", icon=":material/add:", width="stretch", on_click=reset)

    folder = args.merged_dir if mode == MERGED else args.model_dir
    adapter = args.adapter_dir if mode in (LORA, COMPARE) else None
    st.html(
        f'<div class="status"><strong>Qwen3.5-2B</strong><span>{mode}</span><span>{str(device).upper()}</span></div>'
    )
    if demo:
        st.caption("本地演示 · 回答由模型生成，未连接真实业务系统。")
    try:
        if adapter:
            check_adapter(adapter)
        weight_files(folder)
    except (FileNotFoundError, ValueError) as exc:
        st.info(str(exc))
        if mode != BASE:
            st.caption("可切换到原始模型，或在第四章目录完成以下步骤后刷新。")
            commands = ["python trainer/train_lora.py --data dataset/example.jsonl"]
            if mode == MERGED:
                commands.append("python export/merge_lora.py")
            st.code("\n".join(commands), language="bash")
        return

    question = st.chat_input("输入问题，按回车发送", key="question", max_chars=8192)
    if not turns and not (question or "").strip():
        welcome(mode, demo)
        return

    for previous_question, replies in turns:
        st.html(f'<div class="question">{escape(previous_question)}</div>')
        for slot, reply in zip(answer_slots(mode), replies, strict=True):
            slot.markdown(reply)

    if not question or not question.strip():
        return
    question = question.strip()
    messages = [{"role": "system", "content": system}] if system else []
    if rounds:
        for prompt, answers in turns[-rounds:]:
            messages.extend(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": answers[0]}]
            )
    messages.append({"role": "user", "content": question})
    st.html(f'<div class="question">{escape(question)}</div>')
    try:
        with st.spinner("正在准备本地模型…"):
            chat = load_chat(folder, adapter, device)
        replies = []
        for index, slot in enumerate(answer_slots(mode)):
            with slot.container():
                reply = st.write_stream(
                    stream_reply(
                        chat,
                        messages,
                        max_tokens,
                        temperature,
                        disable_lora=(mode == COMPARE and index == 0),
                    ),
                    cursor="▍",
                )
                if not reply or not reply.strip():
                    raise ValueError("本次没有生成正文，请换个问题或调整采样温度。")
                replies.append(reply.strip())
        turns.append((question, replies))
    except Exception as exc:
        st.error(f"加载或生成失败。{exc}")


if __name__ == "__main__":
    args = arguments()
    if st.runtime.exists():
        main(args)
    else:
        # 同时支持 python scripts/web_demo.py 和 streamlit run scripts/web_demo.py。
        from streamlit.web import cli

        sys.argv = [
            "streamlit",
            "run",
            __file__,
            "--server.address=127.0.0.1",
            f"--server.port={args.port}",
            "--browser.gatherUsageStats=false",
            "--",
            *sys.argv[1:],
        ]
        sys.exit(cli.main())
