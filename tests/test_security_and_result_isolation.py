import ast
import copy
import unittest
from pathlib import Path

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

        # Every cookie must be set through a dedicated helper, so no endpoint can
        # write a session cookie with weaker flags.
        setters = {
            function.name
            for function in ast.walk(APP_TREE)
            if isinstance(function, ast.FunctionDef)
            and any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_cookie"
                for node in ast.walk(function)
            )
        }
        self.assertEqual(setters, {"set_session_cookie", "set_locale_cookie", "set_history_cookie"})
        self.assertEqual(APP_SOURCE.count('key="session_id"'), 2)  # set + delete

    def test_all_dynamic_html_is_sanitized(self):
        self.assertIn("dompurify@", TEMPLATE_SOURCE.lower())
        self.assertIn("DOMPurify.sanitize(marked.parse", TEMPLATE_SOURCE)
        self.assertNotIn("userMessageElement.innerHTML", TEMPLATE_SOURCE)
        self.assertIn("messageText.textContent = message", TEMPLATE_SOURCE)
        self.assertEqual(TEMPLATE_SOURCE.count("marked.parse("), 1)
        self.assertIn("DOMPurify.sanitize(assistantHtml)", TEMPLATE_SOURCE)
        self.assertIn("validationMsg.innerHTML = DOMPurify.sanitize(`", TEMPLATE_SOURCE)

if __name__ == "__main__":
    unittest.main()
