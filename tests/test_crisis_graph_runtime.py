"""Run the production graph without constructing external clients or image models."""

import ast
import logging
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, TypedDict, Union
from unittest.mock import MagicMock, Mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph

from agents.crisis_response import build_crisis_response, normalize_crisis_type
from i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES, language_name, validation_text


SOURCE = Path(__file__).resolve().parents[1] / "agents" / "agent_decision.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


class CrisisGraphRuntimeTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = MagicMock()
        self.config.emergency_contacts = SimpleNamespace(region="")
        self.decision = Mock(return_value=AIMessage(content=(
            '{"agent": "CONVERSATION_AGENT", "confidence": 1.0, "reasoning": "test"}'
        )))
        self.config.agent_decision.llm = RunnableLambda(self.decision)
        self.config.conversation.llm.invoke.return_value = AIMessage(content="Hello")
        self.guardrails = Mock()
        self.guardrails.check_output.side_effect = lambda output, *_: output
        self.image_analyzer = Mock()
        self.rag = Mock()
        self.web_search = Mock()
        self.record_call = Mock()
        self.logger = logging.getLogger("tests.crisis_graph")

        # Load the actual graph and entry point, skipping import-time client construction.
        names = {
            "AgentState", "AgentDecision", "extract_input_text",
            "select_low_confidence_route", "create_agent_graph", "init_agent_state",
            "build_thread_config", "restore_conversation_messages", "process_query_streaming",
        }
        namespace = {
            "Dict": Dict, "Optional": Optional, "TypedDict": TypedDict, "Union": Union,
            "AIMessage": AIMessage, "HumanMessage": HumanMessage, "SystemMessage": SystemMessage,
            "JsonOutputParser": JsonOutputParser, "ChatPromptTemplate": ChatPromptTemplate,
            "MessagesState": MessagesState, "StateGraph": StateGraph, "END": END,
            "memory": MemorySaver(), "config": self.config, "logger": self.logger,
            "LocalGuardrails": Mock(return_value=self.guardrails),
            "AgentConfig": SimpleNamespace(
                DECISION_SYSTEM_PROMPT="Route the query.",
                CONFIDENCE_THRESHOLD=0.85,
                image_analyzer=self.image_analyzer,
            ),
            "IMAGE_AGENT_BY_TYPE": {"CHEST X-RAY": "CHEST_XRAY_AGENT"},
            "MedicalRAG": self.rag, "WebSearchProcessorAgent": self.web_search,
            "DEFAULT_LOCALE": DEFAULT_LOCALE, "language_name": language_name,
            "validation_text": validation_text, "time": time,
            "build_crisis_response": build_crisis_response,
            "normalize_crisis_type": normalize_crisis_type,
            "record_agent_call": self.record_call,
            "conversation_store": SimpleNamespace(messages=lambda _: []),
        }
        definitions = [node for node in TREE.body if getattr(node, "name", None) in names]
        exec(compile(ast.Module(definitions, type_ignores=[]), str(SOURCE), "exec"), namespace)
        self.namespace = namespace

    def state(self, query, locale):
        state = self.namespace["init_agent_state"](locale)
        state["current_input"] = query
        state["messages"] = [HumanMessage(content="test input")]
        return state

    def assert_no_downstream_calls(self):
        self.decision.assert_not_called()
        self.config.conversation.llm.invoke.assert_not_called()
        self.config.rag.llm.invoke.assert_not_called()
        self.guardrails.check_output.assert_not_called()
        self.assertEqual(self.image_analyzer.mock_calls, [])
        self.rag.assert_not_called()
        self.web_search.assert_not_called()

    def test_crisis_routes_through_real_graph_and_ends_without_models(self):
        for label in ("ACUTE_MEDICAL", "SELF_HARM_CRISIS", "unknown sensitive label"):
            for locale in SUPPORTED_LOCALES:
                for with_image in (False, True):
                    with self.subTest(label=label, locale=locale, image=with_image):
                        self.guardrails.check_input_safety.reset_mock()
                        self.guardrails.check_input_safety.return_value = {
                            "safe": True, "crisis": label,
                        }
                        query = {"text": "private input", "image": "/unused.png"} if with_image else "private input"
                        graph = self.namespace["create_agent_graph"]()
                        result = graph.invoke(
                            self.state(query, locale),
                            self.namespace["build_thread_config"](f"{label}-{locale}-{with_image}"),
                        )
                        self.guardrails.check_input_safety.assert_called_once_with("private input")
                        self.assertEqual(result["agent_name"], "CRISIS_AGENT")
                        self.assertEqual(result["crisis_category"], normalize_crisis_type(label))
                        self.assertEqual(
                            result["messages"][-1].content,
                            build_crisis_response(label, self.config.emergency_contacts, locale),
                        )
                        self.assertFalse(result["needs_human_validation"])
                        self.assert_no_downstream_calls()

    async def test_streaming_classifies_once_and_returns_the_fixed_response(self):
        for label in ("ACUTE_MEDICAL", "SELF_HARM_CRISIS", "unknown sensitive label"):
            for locale in SUPPORTED_LOCALES:
                with self.subTest(label=label, locale=locale):
                    self.guardrails.check_input_safety.reset_mock()
                    # A second execution would miss the crisis and enter ordinary generation.
                    self.guardrails.check_input_safety.side_effect = [
                        {"safe": True, "crisis": label},
                        {"safe": True, "crisis": None},
                    ]
                    events = [event async for event in self.namespace["process_query_streaming"](
                        "private input", session_id=f"stream-{label}-{locale}", locale=locale,
                    )]
                    self.assertEqual(events[-1], {
                        "type": "response", "agent": "CRISIS_AGENT", "locale": locale,
                        "content": build_crisis_response(label, self.config.emergency_contacts, locale),
                    })
                    self.assertEqual(
                        [event["agent"] for event in events if event["type"] == "status"],
                        ["analyze_input", "route_to_agent", "CRISIS_AGENT"],
                    )
                    self.guardrails.check_input_safety.assert_called_once_with("private input")
                    self.assert_no_downstream_calls()
                    self.assertTrue(self.record_call.call_args.args[2])

    async def test_normal_streaming_still_returns_checked_output_once(self):
        self.guardrails.check_input_safety.return_value = {"safe": True, "crisis": None}
        self.guardrails.check_output.side_effect = None
        self.guardrails.check_output.return_value = "Checked answer"
        events = [event async for event in self.namespace["process_query_streaming"](
            "hello", session_id="normal", locale="en",
        )]
        self.assertEqual(events[-1], {
            "type": "response", "agent": "CONVERSATION_AGENT",
            "locale": "en", "content": "Checked answer",
        })
        self.guardrails.check_input_safety.assert_called_once_with("hello")
        self.decision.assert_called_once()
        self.config.conversation.llm.invoke.assert_called_once()
        self.guardrails.check_output.assert_called_once_with("Hello", "hello", "en")

    async def test_missing_root_output_reports_error_without_restarting_graph(self):
        async def incomplete_stream(*args, **kwargs):
            yield {
                "event": "on_chain_end", "parent_ids": ["root"],
                "data": {"output": {"agent_name": "CRISIS_AGENT"}},
            }

        graph = Mock()
        graph.get_state.return_value = SimpleNamespace(values={})
        graph.astream_events = incomplete_stream
        self.namespace["create_agent_graph"] = Mock(return_value=graph)
        events = [event async for event in self.namespace["process_query_streaming"](
            "private input", session_id="incomplete", locale="en",
        )]
        self.assertEqual(events, [{
            "type": "error", "message": "Graph stream ended without a final state",
        }])
        graph.get_state.assert_called_once_with({"configurable": {"thread_id": "incomplete"}})
        graph.invoke.assert_not_called()
        graph.ainvoke.assert_not_called()
        self.assertFalse(self.record_call.call_args.args[2])

    async def test_image_streaming_preserves_human_validation_metadata(self):
        self.guardrails.check_input_safety.return_value = {"safe": True, "crisis": None}
        self.image_analyzer.analyze_image.return_value = {"image_type": "CHEST X-RAY"}
        self.image_analyzer.classify_chest_xray.return_value = "normal"
        events = [event async for event in self.namespace["process_query_streaming"](
            {"text": "review image", "image": "/unused.png"},
            session_id="image", locale="en",
        )]
        response = events[-1]
        self.assertEqual(response["type"], "response")
        self.assertEqual(response["agent"], "CHEST_XRAY_AGENT, HUMAN_VALIDATION")
        self.assertTrue(response["needs_validation"])
        self.assertIn(validation_text("prompt", "en"), response["content"])
        self.image_analyzer.analyze_image.assert_called_once_with("/unused.png")
        self.image_analyzer.classify_chest_xray.assert_called_once_with("/unused.png")
        self.guardrails.check_output.assert_called_once()

    async def test_stream_errors_are_reported_without_retrying_classification(self):
        self.guardrails.check_input_safety.side_effect = RuntimeError("Classifier unavailable")
        events = [event async for event in self.namespace["process_query_streaming"](
            "private input", session_id="error", locale="en",
        )]
        self.assertEqual(events[-1], {"type": "error", "message": "Classifier unavailable"})
        self.guardrails.check_input_safety.assert_called_once_with("private input")
        self.assert_no_downstream_calls()
        self.assertFalse(self.record_call.call_args.args[2])

    def test_unknown_raw_label_and_user_text_are_not_logged(self):
        secret = "private address and medical details"
        self.guardrails.check_input_safety.return_value = {"safe": True, "crisis": secret}
        graph = self.namespace["create_agent_graph"]()
        with self.assertLogs(self.logger, level="INFO") as logs:
            graph.invoke(self.state(secret, "en"), self.namespace["build_thread_config"]("logs"))
        self.assertNotIn(secret, "\n".join(logs.output))
        self.assertIn("crisis_category: UNSPECIFIED_CRISIS", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
