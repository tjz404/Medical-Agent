import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]


class AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and "src" in attrs:
            self.urls.append(attrs["src"])
        if tag == "link" and "href" in attrs:
            self.urls.append(attrs["href"])


class FrontendAssetsTest(unittest.TestCase):
    def test_all_page_assets_are_local_and_served(self):
        parser = AssetParser()
        parser.feed((ROOT / "templates/index.html").read_text(encoding="utf-8"))
        app = FastAPI()
        app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
        self.assertIn('app.mount("/static", StaticFiles(directory="static"), name="static")',
                      (ROOT / "app.py").read_text(encoding="utf-8"))
        self.assertEqual(len(parser.urls), 6)
        with TestClient(app) as client:
            for url in parser.urls:
                with self.subTest(url=url):
                    self.assertFalse(urlparse(url).netloc)
                    self.assertTrue(url.startswith("/static/vendor/"))
                    self.assertEqual(client.get(url).status_code, 200)
                    if url.endswith(".css"):
                        css_path = ROOT / url.lstrip("/")
                        for font_url in re.findall(r'url\([\s\'"]*([^\s\'"\)]+)', css_path.read_text()):
                            if font_url.startswith("data:"):
                                continue
                            font = (css_path.parent / font_url).resolve()
                            font_route = "/" + font.relative_to(ROOT).as_posix()
                            self.assertEqual(client.get(font_route).status_code, 200)


if __name__ == "__main__":
    unittest.main()
