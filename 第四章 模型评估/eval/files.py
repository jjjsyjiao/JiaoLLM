"""项目路径、结果读写和文件摘要。"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CUSTOM = HERE / "custom"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("需要 JSON 对象")
                    yield data
                except ValueError as exc:
                    raise ValueError(f"{path.name} 第 {line_no} 行格式错误") from exc


def write_lines(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
