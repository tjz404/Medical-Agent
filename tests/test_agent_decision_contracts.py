import ast
import copy
import unittest
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
AGENT_SOURCE = (ROOT / "agents" / "agent_decision.py").read_text(encoding="utf-8")
AGENT_TREE = ast.parse(AGENT_SOURCE)
APP_TREE = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
CONFIG_SOURCE = (ROOT / "config.py").read_text(encoding="utf-8")


def find_node(name, node_type):
    return next(node for node in ast.walk(AGENT_TREE) if isinstance(node, node_type) and node.name == name)


def code_source(name):
    """Unparse a function's executable body, excluding its docstring.

    Prose about what a function must not do would otherwise trip assertions that
    look for forbidden calls.
    """
    function = copy.deepcopy(find_node(name, ast.FunctionDef))
    if (
        function.body
        and isinstance(function.body[0], ast.Expr)
        and isinstance(function.body[0].value, ast.Constant)
        and isinstance(function.body[0].value.value, str)
    ):
        function.body = function.body[1:]
    return ast.unparse(function)


class AgentDecisionContractsTest(unittest.TestCase):
    def test_input_text_extraction_never_leaks_an_image_dict(self):
        function = find_node("extract_input_text", ast.FunctionDef)
        namespace = {}
        exec(compile(ast.Module([function], type_ignores=[]), "agent_decision.py", "exec"), namespace)

        extract = namespace["extract_input_text"]
        self.assertEqual(extract("headache"), "headache")
        self.assertEqual(extract({"text": "check this", "image": "/tmp/x.jpg"}), "check this")
        self.assertEqual(extract({"text": 123, "image": "/tmp/x.jpg"}), "")
        self.assertEqual(extract(None), "")

    def test_low_confidence_route_is_safe_for_each_input_type(self):
        function = find_node("select_low_confidence_route", ast.FunctionDef)
        mapping = {
            "CHEST X-RAY": "CHEST_XRAY_AGENT",
        }
        namespace = {"Optional": Optional, "IMAGE_AGENT_BY_TYPE": mapping}
        exec(compile(ast.Module([function], type_ignores=[]), "agent_decision.py", "exec"), namespace)

        select = namespace["select_low_confidence_route"]
        self.assertEqual(select(False, None), "CONVERSATION_AGENT")
        self.assertEqual(select(True, "BRAIN MRI SCAN"), "CONVERSATION_AGENT")
        self.assertEqual(select(True, "CHEST X-RAY"), "CHEST_XRAY_AGENT")
        self.assertEqual(select(True, "OTHER"), "CONVERSATION_AGENT")

        route_function = find_node("route_to_agent", ast.FunctionDef)
        route_source = ast.unparse(route_function)
        self.assertIn("select_low_confidence_route(has_image, image_type)", route_source)
        self.assertNotIn("needs_validation", route_source)

    def test_unimplemented_brain_tumor_agent_is_not_routable(self):
        self.assertNotIn("BRAIN_TUMOR_AGENT", AGENT_SOURCE)
        self.assertNotIn("BRAIN_TUMOR_AGENT", CONFIG_SOURCE)
        self.assertNotIn("This would be handled by the brain tumor agent", AGENT_SOURCE)

    def test_routing_prompt_has_one_unambiguous_priority_order(self):
        agent_config = find_node("AgentConfig", ast.ClassDef)
        prompt_assignment = next(
            item
            for item in agent_config.body
            if isinstance(item, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "DECISION_SYSTEM_PROMPT" for target in item.targets)
        )
        prompt = ast.literal_eval(prompt_assignment.value)

        self.assertNotIn("no image, always route to the conversation agent", prompt.lower())
        priorities = [
            prompt.index("First, if the user uploads a medical image"),
            prompt.index("Otherwise, if the user asks about recent medical developments"),
            prompt.index("Otherwise, if the user asks a specific medical knowledge question"),
            prompt.index("Use the conversation agent only"),
        ]
        self.assertEqual(priorities, sorted(priorities))

    def test_crisis_labels_route_to_the_deterministic_crisis_node(self):
        route_source = code_source("route_to_agent")

        self.assertIn("state.get('crisis_type')", route_source)
        self.assertIn("'route_target': 'CRISIS_AGENT'", route_source)
        # The decision model must not be consulted for a crisis turn.
        crisis_check = route_source.index("crisis_type")
        self.assertLess(crisis_check, route_source.index("decision_chain.invoke"))

    def test_conversation_agent_no_longer_owns_crisis_handling(self):
        conversation_source = code_source("run_conversation_agent")

        self.assertNotIn("crisis_guidance", conversation_source)
        self.assertNotIn("Crisis response requirement", conversation_source)
        self.assertNotIn("SELF_HARM_CRISIS", conversation_source)
        self.assertNotIn("ACUTE_MEDICAL", conversation_source)

    def test_crisis_node_generates_its_response_without_a_model(self):
        crisis_source = code_source("run_crisis_agent")

        self.assertIn("build_crisis_response", crisis_source)
        self.assertIn("normalize_crisis_type", crisis_source)
        # No generative model, and no re-entry into the LLM-based output guardrails.
        for forbidden in (
            "invoke",
            "decision_chain",
            "config.conversation",
            "config.rag",
            "guardrails",
            "image_analyzer",
        ):
            self.assertNotIn(forbidden, crisis_source)

    def test_crisis_response_never_interpolates_the_user_text(self):
        crisis_source = code_source("run_crisis_agent")

        self.assertNotIn("current_input", crisis_source)
        self.assertNotIn("extract_input_text", crisis_source)

    def test_crisis_node_is_registered_and_ends_the_graph(self):
        graph_source = code_source("create_agent_graph")

        self.assertIn("add_node('CRISIS_AGENT', run_crisis_agent)", graph_source)
        self.assertIn("add_edge('CRISIS_AGENT', END)", graph_source)
        self.assertIn("'CRISIS_AGENT': 'CRISIS_AGENT'", graph_source)
        # A crisis reply must not reach human validation or the output guardrails.
        self.assertNotIn("add_edge('CRISIS_AGENT', 'check_validation')", graph_source)
        self.assertNotIn("add_edge('CRISIS_AGENT', 'apply_guardrails')", graph_source)
        self.assertNotIn("add_edge('CRISIS_AGENT', 'CONVERSATION_AGENT')", graph_source)

    def test_crisis_detection_happens_before_any_image_analysis(self):
        analyze_source = code_source("analyze_input")

        crisis_return = analyze_source.index("'crisis_type': crisis_type")
        image_call = analyze_source.index("image_analyzer.analyze_image")
        self.assertLess(crisis_return, image_call)

    def test_crisis_early_return_cannot_touch_an_unbound_safety_result(self):
        # safety_result only exists inside `if input_text:`; an image-only upload
        # must not reach the crisis branch at all.
        function = find_node("analyze_input", ast.FunctionDef)
        guarded = next(
            node
            for node in ast.walk(function)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "input_text"
        )
        guarded_source = ast.unparse(guarded)
        self.assertIn("safety_result.get('crisis')", guarded_source)

        crisis_reads = [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "safety_result"
        ]
        guarded_reads = [
            node
            for node in ast.walk(guarded)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "safety_result"
        ]
        self.assertEqual(len(crisis_reads), len(guarded_reads))

    def test_crisis_logging_records_the_category_without_user_text(self):
        crisis_source = code_source("run_crisis_agent")

        self.assertIn("crisis_category", crisis_source)
        log_calls = [
            ast.unparse(node)
            for node in ast.walk(find_node("run_crisis_agent", ast.FunctionDef))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "logger"
        ]
        self.assertTrue(log_calls)
        for call in log_calls:
            self.assertNotIn("current_input", call)
            self.assertNotIn("input_text", call)
            self.assertNotIn("messages", call)
            self.assertNotIn("crisis_type", call)

    def test_text_agents_receive_the_extracted_query_variable(self):
        rag_function = find_node("run_rag_agent", ast.FunctionDef)
        web_function = find_node("run_web_search_processor_agent", ast.FunctionDef)

        for function in (rag_function, web_function):
            query_assignment = next(
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "query" for target in node.targets)
            )
            self.assertIsInstance(query_assignment.value, ast.Call)
            self.assertEqual(query_assignment.value.func.id, "extract_input_text")

        rag_call = next(
            node
            for node in ast.walk(rag_function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "process_query"
        )
        self.assertIsInstance(rag_call.args[0], ast.Name)
        self.assertEqual(rag_call.args[0].id, "query")

        web_call = next(
            node
            for node in ast.walk(web_function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "process_web_search_results"
        )
        web_query = next(keyword.value for keyword in web_call.keywords if keyword.arg == "query")
        self.assertIsInstance(web_query, ast.Name)
        self.assertEqual(web_query.id, "query")

    def test_thread_config_is_scoped_to_session(self):
        function = find_node("build_thread_config", ast.FunctionDef)
        namespace = {"Dict": dict}
        exec(compile(ast.Module([function], type_ignores=[]), "agent_decision.py", "exec"), namespace)

        first = namespace["build_thread_config"]("session-a")
        second = namespace["build_thread_config"]("session-b")

        self.assertEqual(first["configurable"]["thread_id"], "session-a")
        self.assertEqual(second["configurable"]["thread_id"], "session-b")
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError):
            namespace["build_thread_config"]("")

    def test_every_http_query_passes_its_session_id(self):
        calls = [
            node
            for node in ast.walk(APP_TREE)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "process_query"
        ]

        self.assertEqual(len(calls), 2)
        for call in calls:
            session_argument = next(keyword.value for keyword in call.keywords if keyword.arg == "session_id")
            self.assertIsInstance(session_argument, ast.Name)
            self.assertEqual(session_argument.id, "session_id")

    def test_routing_nodes_only_return_agent_state_fields(self):
        state = find_node("AgentState", ast.ClassDef)
        state_fields = {
            item.target.id
            for item in state.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }

        for function_name in ("route_to_agent", "handle_human_validation"):
            function = find_node(function_name, ast.FunctionDef)
            for result in (node.value for node in ast.walk(function) if isinstance(node, ast.Return)):
                if isinstance(result, ast.Dict):
                    returned_fields = {key.value for key in result.keys if isinstance(key, ast.Constant)}
                    self.assertLessEqual(returned_fields, state_fields)


if __name__ == "__main__":
    unittest.main()
