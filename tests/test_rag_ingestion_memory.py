import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RagIngestionMemoryTest(unittest.TestCase):
    def test_ingestion_uses_low_memory_parser_without_loading_reranker(self):
        parser_tree = ast.parse((ROOT / "agents/rag_agent/doc_parser.py").read_text())
        parse_document = next(
            node for node in ast.walk(parser_tree)
            if isinstance(node, ast.FunctionDef) and node.name == "parse_document"
        )
        defaults = dict(zip(
            (arg.arg for arg in parse_document.args.args[-5:]),
            map(ast.literal_eval, parse_document.args.defaults[-5:]),
        ))

        self.assertEqual(defaults["image_resolution_scale"], 1.0)
        self.assertFalse(defaults["do_ocr"])
        self.assertFalse(defaults["do_formulas"])
        self.assertIn("DOCLING_ARTIFACTS_PATH", ast.unparse(parse_document))

        rag_tree = ast.parse((ROOT / "agents/rag_agent/__init__.py").read_text())
        init = next(
            node for node in ast.walk(rag_tree)
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        reranker_assignment = next(
            node for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and target.attr == "reranker" for target in node.targets)
        )
        self.assertIsNone(ast.literal_eval(reranker_assignment.value))

        vectorstore_source = (ROOT / "agents/rag_agent/vectorstore_qdrant.py").read_text()
        self.assertEqual(vectorstore_source.count("cache_dir=self.fastembed_cache_path"), 2)

    def test_rag_assets_use_same_origin_urls_and_are_intact(self):
        for relative_path in (
            "agents/rag_agent/vectorstore_qdrant.py",
            "agents/rag_agent/reranker.py",
        ):
            source = (ROOT / relative_path).read_text()
            self.assertNotIn("localhost:8000", source)

        image = ROOT / "data/parsed_docs/brain_tumor_2024-table-1.png"
        self.assertEqual(image.stat().st_size, 21777)
        self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
