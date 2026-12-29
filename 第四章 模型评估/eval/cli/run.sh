#!/usr/bin/env bash
# 基础实战：准备公开题库，直接调用 lm-evaluation-harness 的命令行。
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() {
    echo "用法：bash eval/cli/run.sh [base|lora] [qa|text]"
    echo "默认 base qa。可设置 MODEL_DIR、ADAPTER_DIR、DEVICE 和 OUT_DIR。"
}

mode=${1:-base}
suite=${2:-qa}
if [[ $mode == -h || $mode == --help ]]; then usage; exit 0; fi
if (( $# > 2 )) || [[ $mode != base && $mode != lora ]] || [[ $suite != qa && $suite != text ]]; then
    usage >&2
    exit 2
fi

model=${MODEL_DIR:-models/Qwen3.5-2B}
adapter=${ADAPTER_DIR:-out/adapter}
out=${OUT_DIR:-out/cli/$mode-$suite}
device=${DEVICE:-cpu}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# 本章 LoRA 的目标层在完整 Qwen 模型的 language_model 下。
backend=hf
model_args=("pretrained=$model" dtype=float32 softmax_dtype=float32 max_length=4096 enable_thinking=False)
if [[ $mode == lora ]]; then
    if [[ ! -f "$adapter/adapter_config.json" || ! -f "$adapter/adapter_model.safetensors" ]]; then
        echo "缺少 LoRA 适配器，请检查 $adapter 下的 adapter_config.json 和 adapter_model.safetensors。" >&2
        exit 1
    fi
    backend=hf-multimodal
    model_args+=("peft=$adapter")
fi
if [[ -f "$model/adapter_config.json" ]]; then
    echo "MODEL_DIR 应指向原始底座。请将 LoRA 单独放在 ADAPTER_DIR，并使用 lora 模式。" >&2
    exit 1
fi
if [[ ! -f "$model/config.json" ]]; then
    echo "找不到 $model/config.json，请先下载 Qwen3.5-2B 或设置 MODEL_DIR。" >&2
    exit 1
fi

# 问答用聊天模板。固定续写与滚动评分直接使用原文。
options=(--num_fewshot 0 --seed 42)
if [[ $suite == qa ]]; then
    tasks=(qa_01 qa_30)
    system=$(python -c 'import json; print(json.load(open("dataset/demo.example.json", encoding="utf-8"))["system"])')
    options+=(--apply_chat_template --system_instruction "$system")
else
    tasks=(qa_05 qa_26 qa_27 qa_28 qa_29)
fi

if [[ -e "$out" ]]; then
    echo "$out 已存在，请用 OUT_DIR 指定新目录。" >&2
    exit 1
fi

# 1. 只生成本次要读的 YAML、JSONL 和评分函数副本。
python eval/build.py --model-dir "$model" --data-dir eval/examples \
    --train-data dataset/example.jsonl --tasks "${tasks[@]}" --out "$out/bench"

# 2. 由原生 CLI 加载模型、运行任务并保存结果。
lm_eval --model "$backend" --model_args "${model_args[@]}" \
    --include_path "$out/bench/tasks" --tasks "${tasks[@]}" \
    "${options[@]}" --device "$device" --batch_size 1 \
    --log_samples --output_path "$out/results"

echo "任务配置在 $out/bench/tasks，评分和逐题记录在 $out/results。"
