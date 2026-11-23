import ast
import copy
import unittest
from pathlib import Path

from i18n import LOCALE_COOKIE, SUPPORTED_LOCALES

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
APP_TREE = ast.parse(APP_SOURCE)
AGENT_SOURCE = (ROOT / "agents" / "agent_decision.py").read_text(encoding="utf-8")
AGENT_TREE = ast.parse(AGENT_SOURCE)
TEMPLATE_SOURCE = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def find_function(tree, name):
    return next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name
    )


def load_function(tree, name, namespace):
    function = copy.deepcopy(find_function(tree, name))
    function.decorator_list = []
    function.args.defaults = []
    function.args.kw_defaults = [None for _ in function.args.kw_defaults]
    for argument in function.args.args + function.args.kwonlyargs:
        argument.annotation = None
    function.returns = None
    exec(compile(ast.Module([function], type_ignores=[]), "app.py", "exec"), namespace)
    return namespace[name]


class FakeRequest:
    def __init__(self, accept_language=None):
        self.headers = {"accept-language": accept_language} if accept_language else {}


class RequestLocaleTest(unittest.TestCase):
    def setUp(self):
        from i18n import resolve_locale

        self.request_locale = load_function(
            APP_TREE, "request_locale", {"resolve_locale": resolve_locale, "Request": FakeRequest}
        )

    def test_cookie_choice_wins_over_the_browser_header(self):
        self.assertEqual(self.request_locale(FakeRequest("en-US,en;q=0.9"), "zh"), "zh")

    def test_browser_header_is_used_without_a_cookie(self):
        self.assertEqual(self.request_locale(FakeRequest("zh-CN,zh;q=0.9"), None), "zh")

    def test_english_is_the_final_fallback(self):
        self.assertEqual(self.request_locale(FakeRequest(), None), "en")
        self.assertEqual(self.request_locale(FakeRequest("fr-FR"), "de"), "en")


class LocaleCookieTest(unittest.TestCase):
    def test_locale_cookie_is_readable_by_js_but_still_secure(self):
        class FakeResponse:
            def set_cookie(self, **kwargs):
                self.cookie = kwargs

        set_locale_cookie = load_function(
            APP_TREE, "set_locale_cookie", {"LOCALE_COOKIE": LOCALE_COOKIE}
        )
        response = FakeResponse()
        set_locale_cookie(response, "zh")

        self.assertEqual(response.cookie["key"], LOCALE_COOKIE)
        self.assertEqual(response.cookie["value"], "zh")
        # The UI reads this to render labels, so it cannot be httponly.
        self.assertFalse(response.cookie["httponly"])
        self.assertTrue(response.cookie["secure"])
        self.assertEqual(response.cookie["samesite"], "lax")

    def test_session_cookie_stays_httponly(self):
        class FakeResponse:
            def set_cookie(self, **kwargs):
                self.cookie = kwargs

        set_session_cookie = load_function(APP_TREE, "set_session_cookie", {})
        response = FakeResponse()
        set_session_cookie(response, "session-a")
        self.assertTrue(response.cookie["httponly"])


class LocaleReachesTheGraphTest(unittest.TestCase):
    def test_every_process_query_call_passes_a_resolved_locale(self):
        calls = [
            node
            for node in ast.walk(APP_TREE)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "process_query"
        ]
        self.assertEqual(len(calls), 2)
        for call in calls:
            locale_argument = next(
                keyword.value for keyword in call.keywords if keyword.arg == "locale"
            )
            self.assertIsInstance(locale_argument, ast.Name)
            self.assertEqual(locale_argument.id, "resolved_locale")

    def test_process_query_threads_the_locale_into_the_initial_state(self):
        source = ast.unparse(find_function(AGENT_TREE, "process_query"))
        self.assertIn("init_agent_state(locale)", source)

    def test_init_agent_state_declares_a_locale(self):
        source = ast.unparse(find_function(AGENT_TREE, "init_agent_state"))
        self.assertIn("'locale': locale", source)
        self.assertIn("DEFAULT_LOCALE", source)

    def test_output_guardrails_receive_the_state_locale(self):
        source = ast.unparse(find_function(AGENT_TREE, "apply_output_guardrails"))
        self.assertIn("guardrails.check_output", source)
        self.assertIn("state.get('locale')", source)

    def test_generative_agents_are_told_which_language_to_use(self):
        source = ast.unparse(find_function(AGENT_TREE, "run_conversation_agent"))
        self.assertIn("language_name(", source)
        self.assertIn("response_language", source)

    def test_human_validation_prompt_is_localized(self):
        source = ast.unparse(find_function(AGENT_TREE, "perform_human_validation"))
        self.assertIn("validation_text('prompt'", source)
        self.assertNotIn("Human Validation Required", source)


class ValidateEndpointTest(unittest.TestCase):
    def test_rejection_message_is_no_longer_hardcoded_chinese(self):
        source = ast.unparse(find_function(APP_TREE, "validate_medical_output"))
        self.assertIn("validation_text('rejected'", source)
        self.assertIn("validation_text('confirmed'", source)
        self.assertIn("validation_text('no_comments'", source)
        self.assertNotIn("医生驳回", source)
        self.assertNotIn("Output confirmed by human validator", source)


class LocaleEndpointTest(unittest.TestCase):
    def test_unsupported_locales_are_rejected(self):
        raised = {}

        class FakeHTTPException(Exception):
            def __init__(self, status_code, detail):
                raised["status_code"] = status_code
                raised["detail"] = detail

        class FakeResponse:
            def set_cookie(self, **kwargs):
                self.cookie = kwargs

        from i18n import normalize_locale

        namespace = {
            "normalize_locale": normalize_locale,
            "HTTPException": FakeHTTPException,
            "SUPPORTED_LOCALES": SUPPORTED_LOCALES,
            "set_locale_cookie": lambda response, locale: response.set_cookie(
                key=LOCALE_COOKIE, value=locale
            ),
        }
        set_locale = load_function(APP_TREE, "set_locale", namespace)

        class Payload:
            def __init__(self, locale):
                self.locale = locale

        with self.assertRaises(FakeHTTPException):
            set_locale(Payload("klingon"), FakeResponse())
        self.assertEqual(raised["status_code"], 400)

        response = FakeResponse()
        self.assertEqual(set_locale(Payload("zh-CN"), response)["locale"], "zh")
        self.assertEqual(response.cookie["value"], "zh")


class CrisisNodeRuntimeTest(unittest.TestCase):
    """Execute the crisis node itself, with config mocked, to prove nothing calls a model.

    The node is extracted from the graph closure because importing
    agents.agent_decision would construct the image classifier and a model client.
    """

    def setUp(self):
        from unittest.mock import MagicMock

        from agents.crisis_response import build_crisis_response, normalize_crisis_type
        from i18n import DEFAULT_LOCALE

        function = copy.deepcopy(find_function(AGENT_TREE, "run_crisis_agent"))
        function.args.args[0].annotation = None
        function.returns = None

        class FakeAIMessage:
            def __init__(self, content):
                self.content = content

        class FakeContacts:
            region = ""
            emergency_service = ""
            self_harm_hotline = ""

        self.config = MagicMock()
        self.config.emergency_contacts = FakeContacts()

        namespace = {
            "AIMessage": FakeAIMessage,
            "config": self.config,
            "logger": MagicMock(),
            "DEFAULT_LOCALE": DEFAULT_LOCALE,
            "build_crisis_response": build_crisis_response,
            "normalize_crisis_type": normalize_crisis_type,
        }
        exec(
            compile(ast.Module([function], type_ignores=[]), "agent_decision.py", "exec"),
            namespace,
        )
        self.run_crisis_agent = namespace["run_crisis_agent"]

    def run_node(self, crisis_type, locale="en", user_text="I have chest pain"):
        return self.run_crisis_agent(
            {
                "crisis_type": crisis_type,
                "locale": locale,
                "messages": [],
                "current_input": user_text,
            }
        )

    def test_no_model_is_invoked_for_any_crisis_type_or_locale(self):
        for crisis_type in ("ACUTE_MEDICAL", "SELF_HARM_CRISIS", "something unmapped"):
            for locale in SUPPORTED_LOCALES:
                self.run_node(crisis_type, locale)
        # Every LLM in this project hangs off config; an untouched mock proves that
        # neither the decision model, the conversation model, RAG, web search, the
        # image analyzer, nor the output guardrails ran.
        self.assertEqual(self.config.mock_calls, [])

    def test_agent_name_is_neutral_and_category_is_reported_separately(self):
        result = self.run_node("SELF_HARM_CRISIS")
        # The user sees this label, so it must not expose the crisis classification.
        self.assertEqual(result["agent_name"], "CRISIS_AGENT")
        self.assertNotIn("SELF_HARM", result["agent_name"])
        self.assertEqual(result["crisis_category"], "SELF_HARM_CRISIS")

    def test_unknown_labels_degrade_to_the_most_cautious_category(self):
        self.assertEqual(
            self.run_node("panic")["crisis_category"],
            "UNSPECIFIED_CRISIS",
        )

    def test_response_is_written_to_messages_and_excludes_the_user_text(self):
        secret = "my landlord is at 42 Elm Street"
        result = self.run_node("ACUTE_MEDICAL", "en", secret)
        self.assertNotIn(secret, result["messages"].content)
        self.assertIn("emergency department", result["messages"].content)

    def test_response_language_follows_the_state_locale(self):
        self.assertIn("emergency department", self.run_node("ACUTE_MEDICAL", "en")["messages"].content)
        self.assertIn("急诊科", self.run_node("ACUTE_MEDICAL", "zh")["messages"].content)

    def test_missing_locale_falls_back_to_english(self):
        result = self.run_crisis_agent(
            {"crisis_type": "ACUTE_MEDICAL", "messages": [], "current_input": "hi"}
        )
        self.assertIn("emergency department", result["messages"].content)

    def test_crisis_reply_never_requests_human_validation(self):
        # needs_human_validation would route the reply onward instead of ending.
        self.assertFalse(self.run_node("ACUTE_MEDICAL")["needs_human_validation"])


class FrontendLabelTest(unittest.TestCase):
    def test_internal_node_names_are_never_rendered_directly(self):
        # The raw agent name stays in the JSON response and the logs, but the
        # visible badge must go through the label map.
        self.assertNotIn('<div class="agent-tag">${data.agent}</div>', TEMPLATE_SOURCE)
        self.assertIn('${agentLabel(data.agent)}', TEMPLATE_SOURCE)
        # Validation labels now pre-compute agentLabel before sanitize()
        self.assertIn('validationAgentTag = agentLabel(result.status === "rejected"', TEMPLATE_SOURCE)

    def test_every_routable_agent_has_a_label_in_each_locale(self):
        routable = [
            "CONVERSATION_AGENT",
            "RAG_AGENT",
            "WEB_SEARCH_PROCESSOR_AGENT",
            "CHEST_XRAY_AGENT",
            "CRISIS_AGENT",
            "INPUT_GUARDRAILS",
            "HUMAN_VALIDATION",
        ]
        for name in routable:
            # One entry per locale table.
            self.assertEqual(
                TEMPLATE_SOURCE.count(f"{name}: '"),
                len(SUPPORTED_LOCALES),
                f"{name} is missing a label in some locale",
            )

    def test_comma_joined_agent_names_are_mapped_part_by_part(self):
        self.assertIn(".split(',')", TEMPLATE_SOURCE)
        self.assertIn("agentLabel", TEMPLATE_SOURCE)

    def test_language_switcher_posts_to_the_locale_endpoint(self):
        self.assertIn("id=\"locale-select\"", TEMPLATE_SOURCE)
        self.assertIn("fetch('/locale'", TEMPLATE_SOURCE)
        for locale in SUPPORTED_LOCALES:
            self.assertIn(f'<option value="{locale}">', TEMPLATE_SOURCE)

    def test_default_locale_in_the_frontend_is_english(self):
        self.assertIn("const DEFAULT_LOCALE = 'en';", TEMPLATE_SOURCE)

    def test_server_rendered_locale_is_read_from_a_data_attribute(self):
        # A Jinja expression inside the script block would break JS tooling.
        self.assertIn('data-locale="{{ locale | default(\'en\') }}"', TEMPLATE_SOURCE)
        self.assertIn("document.documentElement.dataset.locale", TEMPLATE_SOURCE)

    def test_no_untranslated_hardcoded_strings_remain_in_the_chat_flow(self):
        # The UI_TEXT tables legitimately contain these strings; what must be gone
        # are the inline literals that bypassed the lookup.
        for text in (
            """<i class="fas fa-play"></i> Play Voice Response""",
            """fa-spin"></i> Generating...';""",
            """triangle"></i> Voice failed';""",
            """error.message || 'There was an error processing your request.'""",
            """errorElement.innerHTML = '<div class="agent-tag">System</div>';""",
        ):
            self.assertNotIn(text, TEMPLATE_SOURCE)

        # And the lookups are actually in place.
        for call in ("uiText('play_voice')", "uiText('generating')", "uiText('generic_error')"):
            self.assertIn(call, TEMPLATE_SOURCE)


if __name__ == "__main__":
    unittest.main()
