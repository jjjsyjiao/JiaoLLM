"""进阶实战。修改这里的实验参数，运行本文件即可生成两版模型的对比报告。"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.files import ROOT
from eval.run import Config, evaluate_models

if __name__ == "__main__":
    experiment = Config(
        model="both",
        model_dir=ROOT / "models/Qwen3.5-2B",
        adapter_dir=ROOT / "out/adapter",
        custom_dir=ROOT / "eval/custom",
        tasks=("qa_01", "qa_30"),  # 全部自定义任务用 ("domain_capability", "business_reliability")
        train_data=ROOT / "dataset/example.jsonl",
        device="cpu",
        batch_size=1,
        out=ROOT / "out/api-pair",
    )
    evaluate_models(experiment)
