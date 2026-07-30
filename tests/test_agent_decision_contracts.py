import ast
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
            "SKIN LESION": "SKIN_LESION_AGENT",
        }
        namespace = {"Optional": Optional, "IMAGE_AGENT_BY_TYPE": mapping}
        exec(compile(ast.Module([function], type_ignores=[]), "agent_decision.py", "exec"), namespace)

        select = namespace["select_low_confidence_route"]
        self.assertEqual(select(False, None), "CONVERSATION_AGENT")
        self.assertEqual(select(True, "BRAIN MRI SCAN"), "CONVERSATION_AGENT")
        self.assertEqual(select(True, "CHEST X-RAY"), "CHEST_XRAY_AGENT")
        self.assertEqual(select(True, "SKIN LESION"), "SKIN_LESION_AGENT")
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

    def test_crisis_labels_bypass_model_routing(self):
        route_function = find_node("route_to_agent", ast.FunctionDef)
        route_source = ast.unparse(route_function)
        conversation_function = find_node("run_conversation_agent", ast.FunctionDef)
        conversation_source = ast.unparse(conversation_function)

        self.assertIn("state.get('crisis_type')", route_source)
        self.assertIn("'route_target': 'CONVERSATION_AGENT'", route_source)
        self.assertIn("SELF_HARM_CRISIS", conversation_source)
        self.assertIn("ACUTE_MEDICAL", conversation_source)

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
