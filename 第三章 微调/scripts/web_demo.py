import logging
import random
import re
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import torch


# 页签、侧栏和对话头像共用同一个本地图标。
MARK = """
<path fill="#e04424" d="M1 6 16 1l15 5-15 6zM1 11l15 6 15-6v5l-15 6-15-6zM1 21l15 6 15-6v5l-15 6-15-6z"/>
"""
ICON = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">{MARK}</svg>'
LOGO = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 34">
    {MARK}
    <text x="43" y="25" font-family="PingFang SC, Microsoft YaHei, sans-serif"
          font-size="22" font-weight="600" fill="#211f1c">模型实验室</text>
</svg>"""
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    name: str(ROOT / folder)
    for name, folder in (
        ("LoRA 医疗微调", "minimind-lora-medical-512"),
        ("预训练模型", "minimind-pretrain-512"),
        ("全量微调模型", "minimind-full-sft-512"),
    )
    if (ROOT / folder / "config.json").is_file()
}
EXAMPLES = (
    ("如何保持健康的生活习惯？", "favorite"),
    ("请介绍一下均衡饮食。", "restaurant"),
    ("什么是大语言模型微调？", "school"),
)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

st.set_page_config(page_title="模型实验室 · 对话", page_icon=ICON, initial_sidebar_state="auto")
st.logo(LOGO, icon_image=ICON, size="large")
st.html(Path(__file__).with_suffix(".css"))


def landscape():
    """用逐渐收拢的贝塞尔曲线画出山脊。"""
    ridges = []
    for i in range(18):
        t = i / 17
        ridges.append(
            f'<path d="M8 101 C88 {102-18*t:.1f} 93 {96-99*t:.1f} 163 {97-48*t:.1f} '
            f'S252 {99-22*t:.1f} 316 101"/>'
        )
    for i in range(14):
        t = i / 13
        ridges.append(
            f'<path d="M65 106 C170 {106-2*t:.1f} 179 {106-86*t:.1f} 255 {106-40*t:.1f} '
            f'S321 {106-6*t:.1f} 354 103"/>'
        )
    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 362 112" aria-hidden="true">
        <circle cx="201" cy="35" r="24" fill="#e04424"/>
        <g fill="none" stroke="#524239" stroke-width=".85">{''.join(ridges)}</g>
    </svg>
    """
    data = b64encode(svg.encode()).decode()
    return f'<img class="landscape" src="data:image/svg+xml;base64,{data}" alt="">'


def section_title(icon, title):
    st.markdown(f":material/{icon}: **{title}**")


def reset_model_conversation():
    # 切换模型时清除旧回答，避免把上一模型的结果归到新模型名下。
    st.session_state.pop("messages", None)
    st.session_state.pop("pending_prompt", None)


with st.sidebar:
    with st.container(key="models"):
        section_title("layers", "模型设置")
        model_source = st.segmented_control(
            "模型来源", ["本地模型", "API"], default="本地模型", required=True,
            label_visibility="collapsed", width="stretch",
        )
        is_local = model_source == "本地模型"
        if is_local:
            if not MODEL_PATHS:
                st.info("尚未找到本地模型，请先运行 convert_to_hf.py 打包权重。")
                st.stop()
            model_name = st.selectbox("当前模型", MODEL_PATHS, on_change=reset_model_conversation)
            model_path = MODEL_PATHS[model_name]
        else:
            api_url = st.text_input("接口地址", value="http://127.0.0.1:8000/v1")
            # 保留原服务的默认请求 ID，界面只显示用户填写的值。
            api_model_id = st.text_input("模型 ID", placeholder="留空使用默认模型").strip() or "minimind"
            model_name = st.text_input("显示名称", value="默认模型").strip() or "默认模型"
            api_key = st.text_input("API 密钥", type="password", placeholder="按需填写") or "none"

    with st.container(key="params"):
        section_title("tune", "生成参数")
        history_rounds = st.slider("历史对话轮数", 0, 3, 0, help="每轮包含一问一答。设为 0 时只发送本次输入。")
        if not is_local:
            temperature = st.slider("采样温度", 0.6, 1.2, 0.85, step=0.01)
        max_tokens = st.slider(
            "最大生成长度（Token）" if is_local else "最大输入长度（字符）",
            256, 8192, 512 if is_local else 8192,
        )
        reduce_repetition = is_local and st.toggle(
            "抑制重复", value=True,
            help="降低重复用词的概率，避免连续 6 个 token 的片段重复出现。",
        )


def process_assistant_content(content):
    # 只允许此处插入的折叠标签，模型返回的 HTML 按文本显示。
    content = escape(content, quote=False).replace("&lt;think&gt;", "<think>").replace("&lt;/think&gt;", "</think>")

    if '<think>' in content and '</think>' in content:
        content = re.sub(r'<think>(.*?)</think>',
                         r'<details><summary>查看推理过程</summary>\1</details>',
                         content, flags=re.DOTALL)
    if '<think>' in content and '</think>' not in content:
        content = re.sub(r'<think>(.*?)$',
                         r'<details open><summary>推理中…</summary>\1</details>',
                         content, flags=re.DOTALL)
    if '<think>' not in content and '</think>' in content:
        content = re.sub(r'(.*?)</think>',
                         r'<details><summary>查看推理过程</summary>\1</details>',
                         content, flags=re.DOTALL)
    return content


@st.cache_resource(show_spinner=False)
def load_model_tokenizer(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = model.eval().to(device)
    return model, tokenizer


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stream_local(history):
    from transformers import TextIteratorStreamer

    model, tokenizer = load_model_tokenizer(model_path)
    setup_seed(random.randint(0, 2 ** 32 - 1))
    new_prompt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = {
        "input_ids": inputs.input_ids,
        "max_new_tokens": max_tokens,
        "num_return_sequences": 1,
        "do_sample": True,
        "attention_mask": inputs.attention_mask,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "streamer": streamer,
    }
    if reduce_repetition:
        generation_kwargs.update(repetition_penalty=1.05, no_repeat_ngram_size=6)

    # generate 异常时也要结束输出流，避免页面一直停在“正在生成”。
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(model.generate, **generation_kwargs)
        task.add_done_callback(lambda result: streamer.end() if result.exception() else None)
        yield from streamer
        task.result()


def stream_api(history):
    from openai import OpenAI

    with OpenAI(api_key=api_key, base_url=api_url) as client:
        response = client.chat.completions.create(
            model=api_model_id, messages=history, stream=True, temperature=temperature,
        )
        for chunk in response:
            if chunk.choices:
                yield chunk.choices[0].delta.content or ""


def fill_example(text):
    st.session_state.input = text


def submit_prompt():
    # 首次发送后，输入框从欢迎页移到对话底部。
    st.session_state.pending_prompt = st.session_state.input


def clear_from(index):
    del st.session_state.messages[index:]


def welcome():
    with st.container(key="welcome", vertical_alignment="center"):
        title = "体验微调后的模型" if is_local else "与模型对话"
        lead = "输入问题，比较预训练、全量微调和 LoRA 微调的回答。" if is_local else "输入问题，查看模型的回答。"
        st.html(f'<div class="intro">{landscape()}<h1>{title}</h1><p>{lead}</p></div>')
        with st.container(key="composer", gap=None):
            st.chat_input("输入消息…", key="input", on_submit=submit_prompt)
            location = device.upper() if is_local else "API"
            st.html(f'<div class="model-info">{escape(model_name)}<span>{location}</span></div>')
        with st.container(key="examples", horizontal=True, horizontal_alignment="center"):
            for text, icon in EXAMPLES:
                st.button(text, icon=f":material/{icon}:", on_click=fill_example, args=(text,))
    st.html('<div class="note">内容由 AI 生成，请注意核实。</div>')


def user_message(text):
    st.html(f'<div class="question">{escape(text)}</div>')


def assistant_message(placeholder, text):
    is_r1 = "R1" in model_name or (not is_local and "R1" in api_model_id)
    if is_r1 and ("<think>" in text or "</think>" in text):
        placeholder.markdown(process_assistant_content(text), unsafe_allow_html=True)
    else:
        placeholder.markdown(text)


def delete_button(index):
    st.button("从此轮删除", key=f"delete_{index}", type="tertiary", icon=":material/delete:",
              help="删除本轮及之后的全部对话", on_click=clear_from, args=(index - 1,))


def main():
    messages = st.session_state.setdefault("messages", [])
    prompt = st.session_state.pop("pending_prompt", None)
    # 先清空欢迎区，避免上次渲染的示例按钮在流式回复期间残留。
    start = st.empty()
    if not messages and not prompt:
        with start.container():
            welcome()
        return

    with st.container(key="conversation", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="chat-title">{escape(model_name)}</div>')
        st.button("新对话", icon=":material/add:", on_click=clear_from, args=(0,))

    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            with st.chat_message("assistant", avatar=ICON):
                assistant_message(st.empty(), message["content"])
                delete_button(i)
        else:
            user_message(message["content"])

    st.chat_input("输入消息…", key="input", on_submit=submit_prompt)
    if not prompt:
        return

    user_message(prompt)
    # 缩短本地模型的回答上限时，保留原来的输入字符上限。
    input_limit = 8192 if is_local else max_tokens
    messages.append({"role": "user", "content": prompt[-input_limit:]})
    history = messages[-(2 * history_rounds + 1):]

    with st.chat_message("assistant", avatar=ICON):
        placeholder = st.empty()
        placeholder.markdown("正在生成…")
        try:
            answer = ""
            for text in stream_local(history) if is_local else stream_api(history):
                if text:
                    answer += text
                    assistant_message(placeholder, answer)
            if not answer.strip():
                answer = "模型没有返回内容，请换个开头再试。"
                placeholder.markdown(answer)
        except Exception:
            logging.exception("模型调用失败")
            answer = ("本地模型加载或生成失败，请检查模型目录和依赖。"
                      if is_local else "API 调用失败，请检查接口地址、模型 ID 和密钥。")
            placeholder.markdown(answer)
        messages.append({"role": "assistant", "content": answer})
        delete_button(len(messages) - 1)


if __name__ == "__main__":
    main()
