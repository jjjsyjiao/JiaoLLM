"""下载两个内置基准的公开评测划分。只发出固定仓库的 GET 请求。"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

RELEASE = {
    "ceval/ceval-exam": "617524a00b307ff6f9933702f724131fe12ca7ce",
    "cambridgeltl/xcopa": "042f78955ba48e6404616762fa6e05e839c3907a",
}


def get(url):
    for trial in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "lm-evaluation-harness-public-data/1"}),
                timeout=35,
            ) as r:
                return r.read()
        except OSError:
            if trial == 2:
                raise
            time.sleep(1 + trial)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fetch(dest):
    jobs = []
    for repo, rev in RELEASE.items():
        tree = json.loads(get(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=true"))
        wanted = (
            [f for f in tree if re.fullmatch(r"[a-z_]+/(?:dev|val)-00000-of-00001\.parquet", f["path"])]
            if repo.startswith("ceval/")
            else [
                f
                for f in tree
                if f["path"] in ["zh/test-00000-of-00001.parquet", "zh/validation-00000-of-00001.parquet"]
            ]
        )
        if len(wanted) != (104 if repo.startswith("ceval/") else 2):
            raise ValueError("Unexpected task count")
        for f in wanted:
            jobs.append((repo, rev, f["path"], f["lfs"]["oid"]))

    def one(job):
        repo, rev, path, digest = job
        fname = dest / repo / path
        if not fname.exists() or sha(fname.read_bytes()) != digest:
            data = get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}")
            if sha(data) != digest:
                raise ValueError(path + " 校验失败")
            fname.parent.mkdir(parents=True, exist_ok=True)
            fname.write_bytes(data)
        print(path, flush=True)
        return dict(repo=repo, revision=rev, path=path, sha256=digest)

    with cf.ThreadPoolExecutor(max_workers=5) as pool:
        manifest = list(pool.map(one, jobs))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


NAMES = ("ceval-valid", "xcopa_zh")
CACHE = Path(__file__).resolve().parents[1] / "public_cache"


def load_public(cache, name):
    """固定官方评测划分，只在读取数据时将仓库名映射到本地 Parquet。"""
    import datasets
    import pyarrow.parquet as pq
    from lm_eval.tasks import TaskManager

    manifest = cache / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("缺少公开题库。请先运行 python eval/public_data.py，或设置 --cache")
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    splits = {}
    for entry in entries:
        repo = entry["repo"]
        if repo not in RELEASE or entry["revision"] != RELEASE[repo]:
            raise ValueError("公开数据集版本不匹配")
        src = entry["path"]
        if not re.fullmatch(r"[a-z_]+/(dev|val|test|validation)-00000-of-00001[.]parquet", src):
            raise ValueError(f"公开题库清单路径无效 {src}")
        path = cache / repo / src
        if sha(path.read_bytes()) != entry["sha256"]:
            raise ValueError(f"文件校验失败 {path}")
        subject, filename = src.split("/")
        split = filename.split("-")[0]
        splits.setdefault((repo, subject), {})[split] = path

    def read(path, name=None, **kwargs):
        return datasets.DatasetDict(
            {s: datasets.Dataset(pq.read_table(file)) for s, file in splits[(path, name)].items()}
        )

    manager = TaskManager()
    with patch.object(datasets, "load_dataset", read):
        loaded = manager.load([name])
    total = 0
    for task in loaded["tasks"].values():
        task.set_config(key="num_fewshot", value=0)
        task.set_fewshot_seed(42)
        total += len(task.eval_docs)
    expected = {"ceval-valid": (52, 1346), "xcopa_zh": (1, 500)}
    if (len(loaded["tasks"]), total) != expected[name]:
        raise ValueError(f"{name} 学科或样本数不匹配")
    return loaded


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE)
    fetch(cli.parse_args().cache)
