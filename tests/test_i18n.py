import unittest

from i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    guardrail_text,
    language_name,
    normalize_locale,
    parse_accept_language,
    resolve_locale,
    validation_text,
)


class LocaleResolutionTest(unittest.TestCase):
    def test_default_locale_is_english(self):
        self.assertEqual(DEFAULT_LOCALE, "en")

    def test_normalize_accepts_supported_tags_and_regional_variants(self):
        self.assertEqual(normalize_locale("en"), "en")
        self.assertEqual(normalize_locale("ZH"), "zh")
        self.assertEqual(normalize_locale("zh-CN"), "zh")
        self.assertEqual(normalize_locale("en_US"), "en")
        self.assertEqual(normalize_locale("  zh-Hans-CN "), "zh")

    def test_normalize_rejects_unsupported_and_malformed_values(self):
        for value in ("", "   ", "fr", "de-DE", None, 42, ["zh"]):
            self.assertIsNone(normalize_locale(value))

    def test_accept_language_respects_quality_then_client_order(self):
        self.assertEqual(parse_accept_language("zh-CN,zh;q=0.9,en;q=0.8"), "zh")
        self.assertEqual(parse_accept_language("en;q=0.4,zh;q=0.9"), "zh")
        # Equal quality keeps the order the client listed.
        self.assertEqual(parse_accept_language("en,zh"), "en")
        # Unsupported languages are skipped rather than blocking the fallback.
        self.assertEqual(parse_accept_language("fr-FR,de;q=0.9,zh;q=0.5"), "zh")

    def test_accept_language_ignores_zero_quality_and_bad_syntax(self):
        self.assertIsNone(parse_accept_language("zh;q=0"))
        self.assertIsNone(parse_accept_language(""))
        self.assertIsNone(parse_accept_language(None))
        self.assertIsNone(parse_accept_language("fr,de"))
        # A malformed q value must not raise; it just loses the candidate.
        self.assertEqual(parse_accept_language("zh;q=abc,en;q=0.5"), "en")

    def test_resolve_prefers_explicit_choice_then_browser_then_english(self):
        self.assertEqual(resolve_locale("zh", "en-US,en;q=0.9"), "zh")
        self.assertEqual(resolve_locale(None, "zh-CN,zh;q=0.9"), "zh")
        self.assertEqual(resolve_locale(None, None), "en")
        # An unsupported cookie value must not win over a usable browser header.
        self.assertEqual(resolve_locale("fr", "zh-CN"), "zh")
        self.assertEqual(resolve_locale("fr", "de-DE"), "en")


class FixedTextTest(unittest.TestCase):
    def test_every_supported_locale_has_all_keys(self):
        for locale in SUPPORTED_LOCALES:
            for key in ("human_review", "disclaimer"):
                self.assertTrue(guardrail_text(key, locale))
            for key in ("prompt", "confirmed", "no_comments"):
                self.assertTrue(validation_text(key, locale))
            self.assertTrue(language_name(locale))

    def test_locales_produce_different_text(self):
        self.assertNotEqual(
            guardrail_text("human_review", "en"),
            guardrail_text("human_review", "zh"),
        )
        self.assertNotEqual(
            validation_text("confirmed", "en"),
            validation_text("confirmed", "zh"),
        )

    def test_unknown_locale_falls_back_to_english_without_raising(self):
        self.assertEqual(guardrail_text("human_review", "fr"), guardrail_text("human_review", "en"))
        self.assertEqual(validation_text("confirmed", None), validation_text("confirmed", "en"))
        self.assertEqual(language_name("fr"), language_name("en"))

    def test_placeholders_are_interpolated(self):
        for locale in SUPPORTED_LOCALES:
            issues = guardrail_text("issues", locale, issues="MISSING_DISCLAIMER")
            self.assertIn("MISSING_DISCLAIMER", issues)
            self.assertNotIn("{issues}", issues)

            rejected = validation_text("rejected", locale, comments="Needs a second read")
            self.assertIn("Needs a second read", rejected)
            self.assertNotIn("{comments}", rejected)


if __name__ == "__main__":
    unittest.main()
