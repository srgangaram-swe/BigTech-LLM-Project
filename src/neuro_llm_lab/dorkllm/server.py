"""Tiny stdlib HTTP server for the dorkLLM web app."""

from __future__ import annotations

import json
import mimetypes
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from neuro_llm_lab.dorkllm.rag import DorkLLMChat
from neuro_llm_lab.logging_utils import get_logger

logger = get_logger(__name__)


def run_server(
    root: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8787,
    open_browser: bool = False,
) -> None:
    """Serve the dorkLLM chat UI and JSON API."""
    chat = DorkLLMChat(root)
    static_root = resources.files("neuro_llm_lab.dorkllm.web")

    class Handler(BaseHTTPRequestHandler):
        server_version = "dorkLLM/0.1"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/health":
                self._json({"ok": True, "corpus_size": chat.corpus_size})
                return
            self._static()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND, "unknown endpoint")
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except json.JSONDecodeError:
                self.send_error(HTTPStatus.BAD_REQUEST, "invalid json")
                return
            message = str(payload.get("message", "")).strip()
            history = payload.get("history", [])
            if not message:
                self.send_error(HTTPStatus.BAD_REQUEST, "message is required")
                return
            self._json(chat.chat(message, history if isinstance(history, list) else []))

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), fmt % args)

        def _static(self) -> None:
            rel = self.path.split("?", 1)[0].lstrip("/") or "index.html"
            if ".." in Path(rel).parts:
                self.send_error(HTTPStatus.BAD_REQUEST, "bad path")
                return
            target = static_root.joinpath(rel)
            if not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "not found")
                return
            body = target.read_bytes()
            ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    logger.info("Serving dorkLLM at %s with %d local chunks", url, chat.corpus_size)
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive shutdown
        logger.info("Stopping dorkLLM server")
    finally:
        httpd.server_close()
