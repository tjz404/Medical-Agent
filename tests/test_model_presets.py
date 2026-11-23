import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch
from urllib.parse import urlsplit


class ModelPresetsTest(unittest.TestCase):
    def test_model_listing_preserves_provider_api_prefix(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text())
        function = copy.deepcopy(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "list_models"))
        function.decorator_list = []
        namespace = {"Optional": Optional, "os": SimpleNamespace(getenv=lambda _: None), "urlsplit": urlsplit}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "app.py", "exec"), namespace)
        response = Mock()
        response.json.return_value = {"data": [{"id": "test-model"}]}
        with patch.dict("sys.modules", {"config": SimpleNamespace(get_runtime_config=lambda *_: "test-key")}), \
                patch("requests.get", return_value=response) as get:
            for base, endpoint in [
                ("https://api.openai.com", "https://api.openai.com/v1/models"),
                ("https://api.deepseek.com/v1/", "https://api.deepseek.com/v1/models"),
                ("https://ark.cn-beijing.volces.com/api/v3", "https://ark.cn-beijing.volces.com/api/v3/models"),
                ("https://dashscope.aliyuncs.com/compatible-mode/v1", "https://dashscope.aliyuncs.com/compatible-mode/v1/models"),
            ]:
                with self.subTest(base=base):
                    result = namespace["list_models"](base_url=base, api_key="test-key")
                    self.assertEqual(result["models"], ["test-model"])
                    self.assertEqual(get.call_args.args[0], endpoint)
                    self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")


if __name__ == "__main__":
    unittest.main()
