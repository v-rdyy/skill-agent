"""A small OpenAI-style HTTP server, so tests see the request bytes a real server would get."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    def __init__(self, reply="ANSWER: 1", models=("qwen3-4b",)):
        """reply: text, or a function from the request to text, None, or a dict of overrides."""
        self.reply, self.models, self.requests = reply, list(models), []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"object": "list", "data": [
                    {"id": m, "object": "model", "created": 0, "owned_by": "x"}
                    for m in fake.models]})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(request)
                out = fake.reply(request) if callable(fake.reply) else fake.reply
                if not isinstance(out, dict):
                    out = {"content": out}
                if "status" in out:
                    self._send(out["status"], {"error": {"message": "fake failure"}})
                    return
                self._send(200, {
                    "id": "x", "object": "chat.completion", "created": 0,
                    "model": request["model"],
                    "choices": [{"index": 0, "finish_reason": out.get("finish_reason", "stop"),
                                 "message": {"role": "assistant", "content": out["content"]}}],
                    "usage": out.get("usage", {"prompt_tokens": 100, "completion_tokens": 7,
                                               "total_tokens": 107}),
                })

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}/v1"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self):
        self._http.shutdown()
        self._http.server_close()
