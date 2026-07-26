import ast
import copy
import os
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from typing import Dict, Optional


ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
APP_TREE = ast.parse(APP_SOURCE)
AGENT_SOURCE = (ROOT / "agents" / "agent_decision.py").read_text(encoding="utf-8")
TEMPLATE_SOURCE = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def find_function(tree, name):
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def load_function(tree, name, namespace):
    function = copy.deepcopy(find_function(tree, name))
    function.decorator_list = []
    exec(compile(ast.Module([function], type_ignores=[]), "app.py", "exec"), namespace)
    return namespace[name]


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        self.detail = detail


class FakeFileResponse:
    def __init__(self, path, media_type, headers):
        self.path = path
        self.media_type = media_type
        self.headers = headers


class SecurityAndResultIsolationTest(unittest.TestCase):
    def test_session_cookie_is_http_only_secure_and_same_site(self):
        class FakeResponse:
            def set_cookie(self, **kwargs):
                self.cookie = kwargs

        response = FakeResponse()
        set_session_cookie = load_function(APP_TREE, "set_session_cookie", {"Response": FakeResponse})
        set_session_cookie(response, "session-a")

        self.assertTrue(response.cookie["httponly"])
        self.assertTrue(response.cookie["secure"])
        self.assertEqual(response.cookie["samesite"], "lax")
        self.assertEqual(APP_SOURCE.count(".set_cookie("), 1)

    def test_all_dynamic_html_is_sanitized(self):
        self.assertIn("dompurify@", TEMPLATE_SOURCE.lower())
        self.assertIn("DOMPurify.sanitize(marked.parse", TEMPLATE_SOURCE)
        self.assertNotIn("userMessageElement.innerHTML", TEMPLATE_SOURCE)
        self.assertIn("messageText.textContent = message", TEMPLATE_SOURCE)
        self.assertEqual(TEMPLATE_SOURCE.count("marked.parse("), 1)
        self.assertIn("DOMPurify.sanitize(assistantHtml)", TEMPLATE_SOURCE)
        self.assertIn("validationMsg.innerHTML = DOMPurify.sanitize(`", TEMPLATE_SOURCE)

    def test_skin_results_are_unique_and_session_scoped(self):
        self.assertNotIn('app.mount("/uploads"', APP_SOURCE)
        self.assertIn('f"{request_id}_segmentation.png"', APP_SOURCE)
        self.assertIn('"segmentation_output": segmentation_path', APP_SOURCE)
        self.assertIn('@app.get("/result-images/{result_id}")', APP_SOURCE)
        self.assertIn('result["session_id"] != session_id', APP_SOURCE)
        self.assertIn('"Cache-Control": "private, no-store"', APP_SOURCE)
        self.assertIn('"result_image": output_path if predicted_mask else None', AGENT_SOURCE)

    def test_result_image_access_enforces_session_ownership(self):
        with tempfile.TemporaryDirectory() as output_dir:
            paths = [os.path.join(output_dir, name) for name in ("first.png", "second.png")]
            for path in paths:
                Path(path).write_bytes(b"png")

            namespace = {
                "Dict": Dict,
                "Optional": Optional,
                "SKIN_LESION_OUTPUT": output_dir,
                "VALIDATION_TTL_SECONDS": 1800,
                "pending_result_images": {},
                "pending_result_images_lock": threading.Lock(),
                "uuid": uuid,
                "time": time,
                "os": os,
                "HTTPException": FakeHTTPException,
                "FileResponse": FakeFileResponse,
                "Cookie": lambda value: value,
            }
            remember = load_function(APP_TREE, "remember_result_image", namespace)
            get_result = load_function(APP_TREE, "get_result_image", namespace)

            first_url = remember("session-a", {"result_image": paths[0]})
            second_url = remember("session-a", {"result_image": paths[1]})
            self.assertNotEqual(first_url, second_url)

            result_id = first_url.rsplit("/", 1)[-1]
            with self.assertRaises(FakeHTTPException) as error:
                get_result(result_id, "session-b")
            self.assertEqual(error.exception.status_code, 403)

            response = get_result(result_id, "session-a")
            self.assertEqual(response.path, os.path.abspath(paths[0]))
            self.assertEqual(response.media_type, "image/png")
            self.assertEqual(response.headers["Cache-Control"], "private, no-store")


if __name__ == "__main__":
    unittest.main()
