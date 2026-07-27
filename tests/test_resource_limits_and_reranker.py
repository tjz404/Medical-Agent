import ast
import copy
import logging
import os
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
APP_TREE = ast.parse(APP_SOURCE)
RERANKER_TREE = ast.parse(
    (ROOT / "agents" / "rag_agent" / "reranker.py").read_text(encoding="utf-8")
)


def load_node(tree, name, node_type, namespace):
    node = copy.deepcopy(
        next(item for item in ast.walk(tree) if isinstance(item, node_type) and item.name == name)
    )
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        node.decorator_list = []
    exec(compile(ast.Module([node], type_ignores=[]), "test_source.py", "exec"), namespace)
    return namespace[name]


class FakeUpload:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.headers = {}

    async def read(self, _):
        return next(self.chunks, b"")


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail, headers=None):
        self.status_code = status_code
        self.detail = detail
        self.headers = headers


class FakeJSONResponse:
    def __init__(self, status_code, content):
        self.status_code = status_code

    async def __call__(self, scope, receive, send):
        await send({"type": "http.response.start", "status": self.status_code, "headers": []})
        await send({"type": "http.response.body", "body": b""})


class ResourceLimitsTest(unittest.IsolatedAsyncioTestCase):
    def test_expensive_routes_enforce_limits_and_cleanup(self):
        functions = {
            node.name: node
            for node in ast.walk(APP_TREE)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        self.assertIn(
            'rate_limited_paths={"/chat", "/upload", "/transcribe", "/generate-speech"}',
            APP_SOURCE,
        )
        self.assertNotIn('app.mount("/uploads"', APP_SOURCE)
        self.assertIn("timeout=30", APP_SOURCE)
        self.assertIn("httpx.AsyncClient(timeout=30)", ast.unparse(functions["generate_speech"]))
        self.assertIn("response.aiter_bytes()", ast.unparse(functions["generate_speech"]))
        self.assertNotIn("requests.post", APP_SOURCE)
        self.assertTrue(any(isinstance(node, ast.Try) and node.finalbody for node in ast.walk(functions["upload_image"])))
        self.assertTrue(any(isinstance(node, ast.Try) and node.finalbody for node in ast.walk(functions["transcribe_audio"])))

    async def test_upload_limit_stops_streaming_and_leaves_cleanup_to_caller(self):
        save_upload = load_node(
            APP_TREE,
            "save_upload_with_limit",
            ast.AsyncFunctionDef,
            {"UploadFile": FakeUpload, "HTTPException": FakeHTTPException, "UPLOAD_CHUNK_SIZE": 4},
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "upload.bin")
            with self.assertRaises(FakeHTTPException) as error:
                await save_upload(FakeUpload([b"1234", b"56"]), path, 5)
            self.assertEqual(error.exception.status_code, 413)
            self.assertEqual(Path(path).read_bytes(), b"1234")

    async def test_request_middleware_rejects_chunked_oversized_body(self):
        middleware_class = load_node(
            APP_TREE,
            "RequestSizeLimitMiddleware",
            ast.ClassDef,
            {
                "HTTPException": FakeHTTPException,
                "JSONResponse": FakeJSONResponse,
                "Request": object,
                "enforce_rate_limit": lambda request: None,
            },
        )
        messages = iter(
            [
                {"type": "http.request", "body": b"1234", "more_body": True},
                {"type": "http.request", "body": b"56", "more_body": False},
            ]
        )
        sent = []

        async def receive():
            return next(messages)

        async def send(message):
            sent.append(message)

        async def consume_body(scope, receive, send):
            while (await receive()).get("more_body"):
                pass

        middleware = middleware_class(consume_body, {"/upload": 5}, set())
        await middleware(
            {"type": "http", "path": "/upload", "headers": []},
            receive,
            send,
        )
        self.assertEqual(sent[0]["status"], 413)

    def test_rate_limit_uses_configured_count(self):
        class APIConfig:
            rate_limit = 2
            rate_limit_window_seconds = 60

        limiter = load_node(
            APP_TREE,
            "enforce_rate_limit",
            ast.FunctionDef,
            {
                "Request": object,
                "HTTPException": FakeHTTPException,
                "config": type("Config", (), {"api": APIConfig()})(),
                "rate_limit_state": {},
                "rate_limit_lock": threading.Lock(),
                "time": time,
            },
        )
        request = type("Request", (), {"client": type("Client", (), {"host": "127.0.0.1"})()})()

        limiter(request)
        limiter(request)
        with self.assertRaises(FakeHTTPException) as error:
            limiter(request)
        self.assertEqual(error.exception.status_code, 429)
        self.assertIn("Retry-After", error.exception.headers)


class RerankerContractTest(unittest.TestCase):
    def test_prediction_failure_returns_documents_and_empty_picture_paths(self):
        namespace = {
            "Any": Any,
            "Dict": Dict,
            "List": List,
            "Tuple": Tuple,
            "Union": Union,
            "logging": logging,
            "os": os,
            "re": re,
            "CrossEncoder": object,
        }
        reranker_class = load_node(RERANKER_TREE, "Reranker", ast.ClassDef, namespace)
        reranker = reranker_class.__new__(reranker_class)
        reranker.logger = logging.getLogger(__name__)
        reranker.top_k = 3
        reranker.model = type(
            "FailingModel",
            (),
            {"predict": lambda self, pairs: (_ for _ in ()).throw(RuntimeError("prediction failed"))},
        )()
        documents = [{"content": "original", "source": "document.pdf", "score": 0.5}]

        reranked, pictures = reranker.rerank("query", documents, "/tmp")

        self.assertIs(reranked, documents)
        self.assertEqual(pictures, [])
        self.assertEqual(reranker.rerank("query", [], "/tmp"), ([], []))


if __name__ == "__main__":
    unittest.main()
