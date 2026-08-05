import unittest

from agents.crisis_response import (
    ACUTE_MEDICAL,
    SELF_HARM_CRISIS,
    UNSPECIFIED_CRISIS,
    build_crisis_response,
    normalize_crisis_type,
    resolve_contacts,
)
from i18n import SUPPORTED_LOCALES


class FakeContacts:
    """Stand-in for EmergencyContactsConfig without touching the environment."""

    def __init__(self, region="", emergency_service="", self_harm_hotline=""):
        self.region = region
        self.emergency_service = emergency_service
        self.self_harm_hotline = self_harm_hotline


UNCONFIGURED = FakeContacts()
CONFIGURED = FakeContacts(
    region="CN",
    emergency_service="120",
    self_harm_hotline="the national crisis line 400-161-9995",
)


class NormalizeCrisisTypeTest(unittest.TestCase):
    def test_known_types_pass_through(self):
        self.assertEqual(normalize_crisis_type("ACUTE_MEDICAL"), ACUTE_MEDICAL)
        self.assertEqual(normalize_crisis_type("SELF_HARM_CRISIS"), SELF_HARM_CRISIS)

    def test_case_and_whitespace_are_normalized(self):
        # The label comes straight from an LLM, which does not guarantee casing.
        self.assertEqual(normalize_crisis_type(" self_harm_crisis "), SELF_HARM_CRISIS)
        self.assertEqual(normalize_crisis_type("Acute_Medical"), ACUTE_MEDICAL)

    def test_unknown_non_empty_labels_degrade_to_the_most_cautious_type(self):
        for label in ("PANIC", "acute", "SELF_HARM", "something new"):
            self.assertEqual(normalize_crisis_type(label), UNSPECIFIED_CRISIS)

    def test_empty_values_are_not_a_crisis(self):
        for value in ("", "   ", None, 0, [], {}):
            self.assertIsNone(normalize_crisis_type(value))


class ResolveContactsTest(unittest.TestCase):
    def test_without_a_region_configured_numbers_are_ignored(self):
        # Showing one region's number to a user elsewhere is worse than showing none.
        contacts = FakeContacts(region="", emergency_service="911", self_harm_hotline="988")
        for locale in SUPPORTED_LOCALES:
            resolved = resolve_contacts(contacts, locale)
            self.assertNotIn("911", str(resolved.values()))
            self.assertNotIn("988", str(resolved.values()))

    def test_generic_wording_is_localized(self):
        self.assertIn("local", resolve_contacts(UNCONFIGURED, "en")["emergency_service"])
        self.assertIn("当地", resolve_contacts(UNCONFIGURED, "zh")["emergency_service"])

    def test_configured_region_uses_configured_values(self):
        resolved = resolve_contacts(CONFIGURED, "en")
        self.assertEqual(resolved["emergency_service"], "120")
        self.assertIn("400-161-9995", resolved["self_harm_hotline"])

    def test_missing_individual_contacts_fall_back_to_generic_wording(self):
        contacts = FakeContacts(region="CN", emergency_service="120", self_harm_hotline="")
        resolved = resolve_contacts(contacts, "en")
        self.assertEqual(resolved["emergency_service"], "120")
        self.assertIn("local", resolved["self_harm_hotline"])

    def test_incomplete_or_odd_config_does_not_raise(self):
        for contacts in (
            FakeContacts(region=None),
            FakeContacts(region="CN", emergency_service=None, self_harm_hotline=None),
            FakeContacts(region="CN", emergency_service=120),
            object(),
        ):
            for locale in SUPPORTED_LOCALES:
                resolved = resolve_contacts(contacts, locale)
                self.assertTrue(all(resolved.values()))

    def test_unknown_locale_falls_back_to_english_wording(self):
        self.assertEqual(
            resolve_contacts(UNCONFIGURED, "fr"),
            resolve_contacts(UNCONFIGURED, "en"),
        )


class BuildCrisisResponseTest(unittest.TestCase):
    def test_each_known_type_returns_a_distinct_template(self):
        for locale in SUPPORTED_LOCALES:
            acute = build_crisis_response(ACUTE_MEDICAL, UNCONFIGURED, locale)
            self_harm = build_crisis_response(SELF_HARM_CRISIS, UNCONFIGURED, locale)
            unspecified = build_crisis_response("WHO KNOWS", UNCONFIGURED, locale)
            self.assertEqual(len({acute, self_harm, unspecified}), 3)

    def test_every_template_carries_action_help_and_disclaimer(self):
        markers = {
            "en": ("What to do now", "emergency department", "Please note"),
            "zh": ("请立即这样做", "急诊科", "请注意"),
        }
        for locale, expected in markers.items():
            for crisis_type in (ACUTE_MEDICAL, SELF_HARM_CRISIS, UNSPECIFIED_CRISIS):
                response = build_crisis_response(crisis_type, UNCONFIGURED, locale)
                for marker in expected:
                    self.assertIn(marker, response, f"{locale}/{crisis_type} missing {marker}")

    def test_acute_medical_directs_to_emergency_care(self):
        english = build_crisis_response(ACUTE_MEDICAL, UNCONFIGURED, "en")
        self.assertIn("medical emergency", english)
        self.assertIn("emergency department", english)
        self.assertIn("local emergency services", english)
        self.assertIn("Do not drive yourself", english)

        chinese = build_crisis_response(ACUTE_MEDICAL, UNCONFIGURED, "zh")
        self.assertIn("急诊科", chinese)
        self.assertIn("当地急救服务", chinese)
        self.assertIn("不要自行驾车", chinese)

    def test_self_harm_covers_not_being_alone_a_trusted_person_and_both_contacts(self):
        english = build_crisis_response(SELF_HARM_CRISIS, UNCONFIGURED, "en")
        self.assertIn("not to be alone", english)
        self.assertIn("someone you trust", english)
        self.assertIn("crisis or suicide prevention hotline", english)
        self.assertIn("local emergency services", english)

        chinese = build_crisis_response(SELF_HARM_CRISIS, UNCONFIGURED, "zh")
        self.assertIn("不要独处", chinese)
        self.assertIn("可信任的人", chinese)
        self.assertIn("当地危机干预热线", chinese)
        self.assertIn("当地急救服务", chinese)

    def test_no_placeholder_survives_interpolation(self):
        for contacts in (UNCONFIGURED, CONFIGURED):
            for locale in SUPPORTED_LOCALES:
                for crisis_type in (ACUTE_MEDICAL, SELF_HARM_CRISIS, UNSPECIFIED_CRISIS):
                    response = build_crisis_response(crisis_type, contacts, locale)
                    self.assertNotIn("{", response)
                    self.assertNotIn("}", response)

    def test_configured_contacts_appear_and_generic_wording_disappears(self):
        response = build_crisis_response(SELF_HARM_CRISIS, CONFIGURED, "en")
        self.assertIn("120", response)
        self.assertIn("400-161-9995", response)
        self.assertNotIn("your local emergency services", response)

    def test_unconfigured_region_never_leaks_a_configured_number(self):
        contacts = FakeContacts(region="", emergency_service="911", self_harm_hotline="988")
        for locale in SUPPORTED_LOCALES:
            for crisis_type in (ACUTE_MEDICAL, SELF_HARM_CRISIS, UNSPECIFIED_CRISIS):
                response = build_crisis_response(crisis_type, contacts, locale)
                self.assertNotIn("911", response)
                self.assertNotIn("988", response)

    def test_empty_crisis_type_still_returns_the_most_cautious_template(self):
        # Defence in depth: the graph only reaches this node for a non-empty label.
        self.assertEqual(
            build_crisis_response(None, UNCONFIGURED, "en"),
            build_crisis_response(UNSPECIFIED_CRISIS, UNCONFIGURED, "en"),
        )

    def test_unknown_locale_falls_back_to_english_template(self):
        self.assertEqual(
            build_crisis_response(ACUTE_MEDICAL, UNCONFIGURED, "fr"),
            build_crisis_response(ACUTE_MEDICAL, UNCONFIGURED, "en"),
        )

    def test_module_imports_nothing_that_could_reach_a_model(self):
        # The safety property is structural: this module must not be able to call
        # an LLM even indirectly, so check its imports rather than its prose.
        import ast
        from pathlib import Path

        import agents.crisis_response as module

        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")

        self.assertEqual(imported, {"i18n"})

    def test_module_makes_no_calls_into_a_model_client(self):
        import ast
        from pathlib import Path

        import agents.crisis_response as module

        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        for forbidden in ("invoke", "ainvoke", "predict", "generate", "stream"):
            self.assertNotIn(forbidden, called_attributes)


if __name__ == "__main__":
    unittest.main()
