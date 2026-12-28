"""用相同的 Qwen 底座、分词器和解码参数运行内置任务与自定义任务。"""

import math
from collections import defaultdict, deque

import torch
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from eval.scoring import details
from utils.lora_utils import load_adapter, load_base, select_dtype, stop_ids


class QwenLM(HFLM):
    """防止输入被截断，记录生成长度，合并三项滚动指标的重复计算。"""

    def __init__(self, *args, full_logits=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lengths = defaultdict(deque)
        self.full_logits = full_logits
        self.checked = False

    def loglikelihood_rolling(self, requests, **kwargs):
        unique = {r.args[0]: r for r in requests}
        scores = super().loglikelihood_rolling(list(unique.values()), **kwargs)
        by_text = dict(zip(unique, scores, strict=True))
        return [by_text[r.args[0]] for r in requests]

    def _loglikelihood_tokens(self, requests, **kwargs):
        self.longest = max(len(c) for _, _, c in requests)
        if any(len(x) + len(c) - 1 > self.max_length for _, x, c in requests):
            raise ValueError("题目过长，条件似然计算将截断上下文")
        return super()._loglikelihood_tokens(requests, **kwargs)

    def _model_call(self, inps, **kwargs):
        # harness 对因果模型右侧补零。只保留覆盖候选和右侧填充的 logits，降低显存占用。
        width = inps.shape[1]
        if self.full_logits or width <= self.longest + 8:
            return super()._model_call(inps, **kwargs)
        shortest = min(
            next((i for i in range(width, 0, -1) if row[i - 1] != 0), 0) for row in inps.tolist()
        )
        tail = min(width, width - shortest + self.longest)
        logits = self.model(inps, logits_to_keep=tail).logits
        if not self.checked and width <= 200:
            reference = super()._model_call(inps, **kwargs)[:, -tail:, :]
            if not torch.allclose(logits.float(), reference.float(), rtol=0.01, atol=0.04):
                raise ValueError("尾部 logits 校验失败，请增加 --full-logits 后重试")
            self.checked = True
        return logits

    def _model_generate(self, context, max_length, stop, **kwargs):
        outputs = super()._model_generate(context, max_length, stop, **kwargs)
        eos = set(stop_ids(self.tokenizer))
        for ids, result, mask in zip(
            context.tolist(), outputs.tolist(), kwargs["attention_mask"].tolist(), strict=True
        ):
            key = tuple(x for x, m in zip(ids, mask, strict=True) if m)
            seq = result[len(ids) :]
            n = next((i for i, x in enumerate(seq) if x in eos), len(seq))
            self.lengths[key].append((n, n >= max_length - len(ids)))
        return outputs


def load_lm(args, tokenizer, mode):
    model = load_base(args.model_dir, select_dtype(args.device))
    model.generation_config.eos_token_id = stop_ids(tokenizer)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    if mode == "lora":
        model = load_adapter(model, args.adapter_dir)
        if not model.active_adapters or not any("lora_A" in name for name, _ in model.named_parameters()):
            raise ValueError("未启用有效的 LoRA 适配器")
    model.to(args.device).eval()
    return QwenLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=args.batch_size,
        max_length=4096,
        enable_thinking=False,
        softmax_dtype="float32",
        logits_cache=True,
        full_logits=args.full_logits,
    )


def load_tasks(path, rows):
    manager = TaskManager(include_path=str(path), include_defaults=False)
    selected = manager.load(sorted({row["top"] for row in rows}))
    if set(selected["tasks"]) != {r["task"] for r in rows}:
        raise ValueError("分组加载的任务与指标表不一致")
    for task in selected["tasks"].values():
        task.set_fewshot_seed(42)
    return selected["tasks"]


def check_prompts(lm, tasks, system, max_tokens):
    for task in tasks.values():
        for doc in task.test_docs():
            if task.OUTPUT_TYPE == "loglikelihood_rolling":
                if len(lm.tok_encode(doc["text"])) != doc["tokens"]:
                    raise ValueError(f"{doc['id']} 滚动文本的分词结果不一致")
                continue
            if task.OUTPUT_TYPE == "loglikelihood":
                q, c = doc["question"], doc["continuation"]
                left, right = lm._encode_pair(q, c)
                if lm.tok_decode(left) != q or lm.tok_decode(right) != c:
                    raise ValueError(f"{doc['id']} 上下文与续写边界异常")
                continue
            messages = [{"role": "system", "content": system}] if system else []
            messages.append({"role": "user", "content": task.doc_to_text(doc)})
            expected = lm.apply_chat_template(messages)
            actual = task.fewshot_context(
                doc,
                0,
                system_instruction=system,
                apply_chat_template=True,
                fewshot_as_multiturn=True,
                chat_template=lm.apply_chat_template,
            )
            budget = max_tokens if task.OUTPUT_TYPE == "generate_until" else 1
            if actual != expected or len(lm.tok_encode(actual)) + budget > lm.max_length:
                raise ValueError(f"{doc['id']} 模板不符或输入过长")


def record(spec, sample, lm):
    doc = sample["doc"]
    kind, key = spec["type"], spec["key"]
    response = sample["filtered_resps"]
    value = sample[key]
    result = dict(**spec, doc=doc, prompt_hash=sample["prompt_hash"], denominator=1)
    if kind == "multiple_choice":
        if [x[1] for x in sample["arguments"]] != list("ABCD"):
            raise ValueError("选择题候选与配置不符")
        scores = [float(p[0]) for p in response]
        predicted = scores.index(max(scores))
        result.update(
            scores=scores, prediction=doc["choices"][predicted], tie=scores.count(max(scores)) > 1
        )
    elif kind == "generate_until":
        prediction = response[0]
        if key == "pass_rate":
            value = value[1]
        hits, veto = details(doc, prediction)
        result.update(prediction=prediction, hits=hits, veto=veto)
        if hasattr(lm, "lengths"):
            ids = tuple(lm.tok_encode(sample["arguments"][0][0]))
            n, limit = lm.lengths[ids].popleft()
            result.update(generated_tokens=n, limit_hit=limit)
    elif kind == "loglikelihood":
        if tuple(sample["arguments"][0]) != (doc["question"], doc["continuation"]):
            raise ValueError("续写任务额外拼接了提示词")
    elif kind == "loglikelihood_rolling":
        if tuple(sample["arguments"][0]) != (doc["text"],):
            raise ValueError("滚动任务输入发生变化")
        value, result["denominator"] = value
    result["value"] = float(value)
    if not math.isfinite(result["value"]):
        raise ValueError(f"{doc['id']} 得分无效")
    return result


def custom(lm, tasks, rows, system, max_tokens):
    check_prompts(lm, tasks, system, max_tokens)
    results = []
    for kind in ("multiple_choice", "loglikelihood", "loglikelihood_rolling", "generate_until"):
        selected = [r for r in rows if r["type"] == kind]
        if not selected:
            continue
        chat = kind in ("multiple_choice", "generate_until")
        subset = {r["task"]: tasks[r["task"]] for r in selected}
        evaluated = evaluator.evaluate(
            lm=lm,
            task_dict={"tasks": subset},
            log_samples=True,
            bootstrap_iters=0,
            system_instruction=system if chat else None,
            apply_chat_template=chat,
            fewshot_as_multiturn=chat,
        )
        for spec in selected:
            name = spec["task"]
            metric = evaluated["results"][name][spec["key"] + ",none"]
            samples = evaluated["samples"][name]
            if len(samples) != len(tasks[name].eval_docs):
                raise ValueError(f"{name} 有样本未评测")
            for sample in samples:
                results.append(dict(record(spec, sample, lm), framework_score=float(metric)))
    if any(getattr(lm, "lengths", {}).values()):
        raise ValueError("部分生成长度未能关联到样本")
    return results


def general(lm, name, loaded):
    """沿用原生任务模板，独立核对每道题和按样本汇总的准确率。"""
    evaluated = evaluator.evaluate(
        lm=lm,
        task_dict=loaded,
        log_samples=True,
        bootstrap_iters=0,
        apply_chat_template=False,
        system_instruction=None,
    )
    rows = []
    for task, samples in evaluated["samples"].items():
        for s in samples:
            scores = [float(pair[0]) for pair in s["filtered_resps"]]
            predicted = scores.index(max(scores))
            answer = int(s["target"])
            if not all(map(math.isfinite, scores)) or int(predicted == answer) != s["acc"]:
                raise ValueError(f"{task} 内置判分与候选对数似然不一致")
            uid = f"{task}:{s['doc_id']}"
            rows.append(
                dict(
                    section="通用能力评估",
                    group_name=name,
                    task=name,
                    name=name,
                    type="multiple_choice",
                    key="acc",
                    extra="",
                    scores=scores,
                    prediction=predicted,
                    tie=scores.count(max(scores)) > 1,
                    doc=dict(id=uid, scene=uid, answer=answer, hash=s["doc_hash"]),
                    prompt_hash=s["prompt_hash"],
                    value=int(s["acc"]),
                    denominator=1,
                )
            )
    metric = float(evaluated["results"][name]["acc,none"])
    if not math.isclose(sum(r["value"] for r in rows) / len(rows), metric):
        raise ValueError(f"{name} 微平均与框架结果不一致")
    return [dict(r, framework_score=metric) for r in rows]
