"""在回环地址验证裁判请求与错误处理。只返回手写测试分数。"""

import json
import os
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch


def example_grade(item):
    """固定返回部分覆盖、未通过或有关键错误，便于与规则分区分。"""
    metric = item["metric"]
    score = {"pass_rate": 0, "key_point_coverage": 1, "critical_error_rate": 1}[metric]
    risk = 1 if item["risk_metric"] else None
    return {"score": score, "risk": risk, "note": "测试裁判 <复核依据>"}


@contextmanager
def judge_server(reply=example_grade):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            item = json.loads(data["messages"][1]["content"])
            calls.append((data, item))
            if (
                self.path != "/v1/chat/completions"
                or self.headers.get("Authorization") != "Bearer local-test"
            ):
                self.send_error(401)
                return
            grade = reply(item)
            if isinstance(grade, int):
                self.send_error(grade, "local-test")
                return
            content = json.dumps(grade, ensure_ascii=False) if isinstance(grade, dict) else grade
            choice = {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            payload = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            with patch.dict(
                os.environ,
                JUDGE_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1/",
                JUDGE_API_KEY="local-test",
            ):
                yield calls
        finally:
            server.shutdown()
            worker.join()
