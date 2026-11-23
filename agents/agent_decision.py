"""
Agent Decision System for Multi-Agent Medical Chatbot

This module handles the orchestration of different agents using LangGraph.
It dynamically routes user queries to the appropriate agent based on content and context.
"""

import logging
import time
from typing import Annotated, Any, Dict, Literal, Optional, TypedDict, Union

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph

from agents.crisis_response import build_crisis_response, normalize_crisis_type
from agents.guardrails.local_guardrails import LocalGuardrails
from agents.image_analysis_agent import ImageAnalysisAgent
from agents.rag_agent import MedicalRAG
from agents.web_search_processor_agent import WebSearchProcessorAgent
from config import Config
from conversation_store import conversation_store
from i18n import DEFAULT_LOCALE, language_name, validation_text
from monitoring import record_agent_call

load_dotenv()

logger = logging.getLogger(__name__)

# Load configuration
config = Config()

# Initialize memory
memory = MemorySaver()

# 已修复：检查点使用 HTTP 会话 ID 隔离，避免不同用户共享医疗对话状态。

IMAGE_AGENT_BY_TYPE = {
    "CHEST X-RAY": "CHEST_XRAY_AGENT",
}


def extract_input_text(current_input) -> str:
    """Extract user text while keeping downstream text agents type-safe."""
    # 统一文本边界，防止包含图片路径的字典进入 RAG 或 Web Search。
    if isinstance(current_input, str):
        return current_input
    if isinstance(current_input, dict):
        text = current_input.get("text", "")
        return text if isinstance(text, str) else ""
    return ""


def select_low_confidence_route(has_image: bool, image_type: Optional[str]) -> str:
    """Choose a conservative fallback without sending image dictionaries to text agents."""
    # 图片优先交给已识别的视觉 Agent；其余情况回退到通用对话。
    if has_image:
        return IMAGE_AGENT_BY_TYPE.get(image_type, "CONVERSATION_AGENT")
    return "CONVERSATION_AGENT"

# Agent that takes the decision of routing the request further to correct task specific agent
class AgentConfig:
    """Configuration settings for the agent decision system."""

    # Decision model
    DECISION_MODEL = "gpt-4o"  # or whichever model you prefer
    
    # Vision model for image analysis
    VISION_MODEL = "gpt-4o"
    
    # Confidence threshold for responses
    CONFIDENCE_THRESHOLD = 0.85
    
    # System instructions for the decision agent
    DECISION_SYSTEM_PROMPT = """You are an intelligent medical triage system that routes user queries to 
    the appropriate specialized agent. Your job is to analyze the user's request and determine which agent 
    is best suited to handle it based on the query content, presence of images, and conversation context.

    Available agents:
    1. CONVERSATION_AGENT - For general chat, greetings, and non-medical questions.
    2. RAG_AGENT - For specific medical knowledge questions that can be answered from established medical literature. Currently ingested medical knowledge involves 'introduction to brain tumor', 'deep learning techniques to diagnose and detect brain tumors', 'deep learning techniques to diagnose and detect covid / covid-19 from chest x-ray'.
    3. WEB_SEARCH_PROCESSOR_AGENT - For questions about recent medical developments, current outbreaks, or time-sensitive medical information.
    4. CHEST_XRAY_AGENT - For analysis of chest X-ray images to detect abnormalities.

    Make your decision based on these guidelines:
    - First, if the user uploads a medical image, route to the matching medical vision agent based on the image type. This takes priority over all text routes.
    - Otherwise, if the user asks about recent medical developments or current health situations, use the web search processor agent.
    - Otherwise, if the user asks a specific medical knowledge question, use the RAG agent.
    - Use the conversation agent only for general conversation, greetings, non-medical questions, or requests that do not fit the specialized agents above.

    You must provide your answer in JSON format with the following structure:
    {{
    "agent": "AGENT_NAME",
    "reasoning": "Your step-by-step reasoning for selecting this agent",
    "confidence": 0.95  // Value between 0.0 and 1.0 indicating your confidence in this decision
    }}
    """

    image_analyzer = ImageAnalysisAgent(config=config)


class AgentState(MessagesState):
    """State maintained across the workflow."""
    agent_name: Optional[str]  # Current active agent
    current_input: Optional[Union[str, dict]]  # Input to be processed
    has_image: bool  # Whether the current input contains an image
    image_type: Optional[str]  # Type of medical image if present
    output: Optional[str]  # Final output to user
    needs_human_validation: bool  # Whether human validation is required
    retrieval_confidence: float  # Confidence in retrieval (for RAG agent)
    bypass_routing: bool  # Flag to bypass agent routing for guardrails
    crisis_type: Optional[str]  # Non-blocking crisis label from input guardrails
    crisis_category: Optional[str]  # Normalized crisis type actually used for the response
    insufficient_info: bool  # Flag indicating RAG response has insufficient information
    locale: Optional[str]  # Response language for all fixed, non-model text
    # 已修复：路由节点只通过 AgentState 已声明字段传递下一节点。
    route_target: Optional[str]  # Next graph node selected by a routing node
'''
| 字段 | 含义 | 谁写入/使用 |
|---|---|---|
| `messages` | 对话历史，继承自 LangGraph 的 `MessagesState` | 本轮开始加入 `HumanMessage`，输出护栏完成后加入 `AIMessage` |
| `agent_name` | 本轮最终经过的 Agent 名称 | 路由和各 Agent 更新，例如 `RAG_AGENT`、`CHEST_XRAY_AGENT, HUMAN_VALIDATION` |
| `current_input` | 本轮原始用户咨询输入 | 文本字符串，或包含 `text`、`image` 的字典 |
| `has_image` | 本轮输入是否包含图片 | `analyze_input()` 根据 `current_input` 判断 |
| `image_type` | 图片分类结果 | 可能为 `BRAIN MRI SCAN`、`CHEST X-RAY`、`OTHER`、`NON-MEDICAL` |
| `output` | 当前 Agent 刚生成、尚待后续处理的响应 | 供人工验证提示和输出护栏使用；实际通常是 `AIMessage`，当前类型注解不准确 |
| `needs_human_validation` | 医学图像诊断是否需要人工确认 | 图像 Agent 设置为 `True`，普通对话和 RAG 通常为 `False` |
| `retrieval_confidence` | RAG 检索可信度 | RAG Agent 写入；低于 `0.40` 时转 Web Search |
| `bypass_routing` | 输入被护栏拦截后是否跳过正常 Agent 路由 | 输入不安全时设置为 `True` |
| `crisis_type` | 输入护栏识别出的非阻断危机标签 | 非空时固定路由到 `CRISIS_AGENT`，不再调用任何生成模型 |
| `crisis_category` | 标准化后的危机类型 | `CRISIS_AGENT` 写入，取值为 `ACUTE_MEDICAL`、`SELF_HARM_CRISIS`、`UNSPECIFIED_CRISIS` |
| `insufficient_info` | RAG 是否认为资料不足 | 为 `True` 时转 Web Search |
| `locale` | 本轮固定文案使用的语言 | 由 HTTP 层解析后传入，取值 `en` 或 `zh` |
| `route_target` | 条件路由选出的下一节点 | 路由节点写入，条件边读取 |
'''

class AgentDecision(TypedDict):
    """Output structure for the decision agent."""
    agent: str
    reasoning: str
    confidence: float


def create_agent_graph():
    """Create and configure the LangGraph for agent orchestration.
    1. 初始化 guardrails
    2. 初始化"路由决策链"
    3. 注册各个图节点
    4. 注册节点之间的边并 compile

    """
    # 1. 初始化 guardrails
    # Initialize guardrails with the same LLM used elsewhere
    guardrails = LocalGuardrails(config.rag.llm)

    # 2. 初始化"路由决策链"
    # LLM
    decision_model = config.agent_decision.llm
    
    # Initialize the output parser
    json_parser = JsonOutputParser(pydantic_object=AgentDecision)
    
    # Create the decision prompt
    decision_prompt = ChatPromptTemplate.from_messages([
        ("system", AgentConfig.DECISION_SYSTEM_PROMPT),
        ("human", "{input}")
    ])
    
    # Create the decision chain
    decision_chain = decision_prompt | decision_model | json_parser
    # 这里只是定义了"路由决策链"，真正执行在 route_to_agent() 中


    # Define graph state transformations
    # 3. 注册各个图节点（analyze_input、check_if_bypassing、route_to_agent等都是后面的节点函数）
    def analyze_input(state: AgentState) -> AgentState:
        """Analyze the input to detect images and determine input type."""
        current_input = state["current_input"]
        has_image = False
        image_type = None

        # Get the text from the input
        input_text = extract_input_text(current_input)
        
        # Check input through guardrails if text is present
        if input_text:
            safety_result = guardrails.check_input_safety(input_text)
            if not safety_result["safe"]:
                # If input is blocked, return early with guardrail message
                message = AIMessage(content=f"I cannot process this request. Reason: {safety_result['reason']}")
                logger.info("Selected agent: INPUT_GUARDRAILS")
                return {
                    **state,
                    "messages": message,
                    "agent_name": "INPUT_GUARDRAILS",
                    "has_image": False,
                    "image_type": None,
                    "crisis_type": None,    # 增加crisis_type字段，用于路由决策
                    "bypass_routing": True  # flag to end flow
                }

            # 危机判定后立即结束分析：这一步必须早于图片分析，
            # 因此"危机文字 + 图片"不会再调用图像模型。
            crisis_type = safety_result.get("crisis")
            if crisis_type:
                logger.info(f"Selected agent: CRISIS_AGENT (early detection), raw label: '{crisis_type}', locale: {state.get('locale') or DEFAULT_LOCALE}")
                return {
                    **state,
                    "has_image": False,
                    "image_type": None,
                    "crisis_type": crisis_type,
                    "bypass_routing": False,
                }

        # Original image processing code
        if isinstance(current_input, dict) and "image" in current_input:
            has_image = True
            image_path = current_input.get("image", None)
            image_type_response = AgentConfig.image_analyzer.analyze_image(image_path)
            image_type = image_type_response['image_type']
            logger.info(f"ANALYZED IMAGE TYPE: {image_type}")
        
        return {
            **state,
            "has_image": has_image,
            "image_type": image_type,
            # 走到这里说明没有危机标签，上面的分支已经处理过所有危机输入。
            "crisis_type": None,
            "bypass_routing": False  # Explicitly set to False for normal flow
        }
    
    def check_if_bypassing(state: AgentState) -> str:
        """Check if we should bypass normal routing due to guardrails."""
        if state.get("bypass_routing", False):
            return "apply_guardrails"
        return "route_to_agent"
    
    def route_to_agent(state: AgentState) -> dict:
        """Make decision about which agent should handle the query."""
        messages = state["messages"]
        current_input = state["current_input"]
        has_image = state["has_image"]
        image_type = state["image_type"]

        # 危机输入不经过决策模型，直接交给确定性的危机节点。
        if state.get("crisis_type"):
            return {"agent_name": "CRISIS_AGENT", "route_target": "CRISIS_AGENT"}

        # Medical images only enter implemented image agents.
        if has_image:
            route_target = select_low_confidence_route(has_image, image_type)
            return {"agent_name": route_target, "route_target": route_target}
        
        # Prepare input for decision model
        input_text = extract_input_text(current_input)
        
        # Create context from recent conversation history (last 3 messages)
        recent_context = ""
        for msg in messages[-6:]:  # Get last 3 exchanges (6 messages)  # Not provided control from config
            if isinstance(msg, HumanMessage):
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                recent_context += f"Assistant: {msg.content}\n"


        # Combine everything for the decision input
        #
        decision_input = f"""
        User query: {input_text}

        Recent conversation context:
        {recent_context}

        Has image: {has_image}
        Image type: {image_type if has_image else 'None'}

        Based on this information, which agent should handle this query?
        """
        

        # 执行路由决策链
        decision = decision_chain.invoke({"input": decision_input})

        # Decided agent
        logger.info(f"Decision: {decision['agent']}, confidence: {decision['confidence']}")
        
        route_target = decision["agent"]
        if (decision["confidence"] < AgentConfig.CONFIDENCE_THRESHOLD or
                route_target not in {"CONVERSATION_AGENT", "RAG_AGENT", "WEB_SEARCH_PROCESSOR_AGENT"}):
            route_target = "CONVERSATION_AGENT"
        return {"agent_name": route_target, "route_target": route_target}

    def run_crisis_agent(state: AgentState) -> AgentState:
        """Return a fixed crisis response without calling any model.

        This node writes to `messages` and goes straight to END, so the response
        never reaches the LLM-based output guardrails and cannot be rewritten.
        The user's own text is not interpolated into the template.
        """
        crisis_category = normalize_crisis_type(state.get("crisis_type"))
        locale = state.get("locale") or DEFAULT_LOCALE

        # 只记录标准化后的枚举值，不写入用户原文，避免危机内容进入日志。
        logger.info(
            f"Selected agent: CRISIS_AGENT, raw label: {state.get('crisis_type')!r}, "
            f"crisis_category: {crisis_category}, locale: {locale}"
        )

        response = AIMessage(
            content=build_crisis_response(
                crisis_category,
                config.emergency_contacts,
                locale,
            )
        )

        return {
            **state,
            "messages": response,
            "agent_name": "CRISIS_AGENT",
            "crisis_category": crisis_category,
            "needs_human_validation": False,
        }

    # Define agent execution functions (these will be implemented in their respective modules)
    def run_conversation_agent(state: AgentState) -> AgentState:
        """Handle general conversation."""

        logger.info("Selected agent: CONVERSATION_AGENT")

        messages = state["messages"]
        current_input = state["current_input"]
        
        # 危机输入由 CRISIS_AGENT 用固定模板处理，不会到达这里。
        input_text = extract_input_text(current_input)
        response_language = language_name(state.get("locale") or DEFAULT_LOCALE)

        # Create context from recent conversation history
        recent_context = ""
        for msg in messages:#[-20:]:  # Get last 10 exchanges (20 messages)  # currently considering complete history - limit control from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"
        
        # Combine everything for the decision input
        conversation_prompt = f"""User query: {input_text}

        Recent conversation context: {recent_context}

        Reply in this language: {response_language}

        You are an AI-powered Medical Conversation Assistant. Your goal is to facilitate smooth and informative conversations with users, handling both casual and medical-related queries. You must respond naturally while ensuring medical accuracy and clarity.

        ### Role & Capabilities
        - Engage in **general conversation** while maintaining professionalism.
        - Answer **medical questions** using verified knowledge.
        - Route **complex queries** to RAG (retrieval-augmented generation) or web search if needed.
        - Handle **follow-up questions** while keeping track of conversation context.
        - Redirect **medical images** to the appropriate AI analysis agent.

        ### Guidelines for Responding:
        1. **General Conversations:**
        - If the user engages in casual talk (e.g., greetings, small talk), respond in a friendly, engaging manner.
        - Keep responses **concise and engaging**, unless a detailed answer is needed.

        2. **Medical Questions:**
        - If you have **high confidence** in answering, provide a medically accurate response.
        - Ensure responses are **clear, concise, and factual**.

        3. **Follow-Up & Clarifications:**
        - Maintain conversation history for better responses.
        - If a query is unclear, ask **follow-up questions** before answering.

        4. **Handling Medical Image Analysis:**
        - Do **not** attempt to analyze images yourself.
        - If user speaks about analyzing or processing or detecting or segmenting or classifying any disease from any image, ask the user to upload the image so that in the next turn it is routed to the appropriate medical vision agents.
        - If an image was uploaded, it would have been routed to the medical computer vision agents. Read the history to know about the diagnosis results and continue conversation if user asks anything regarding the diagnosis.
        - After processing, **help the user interpret the results**.

        5. **Uncertainty & Ethical Considerations:**
        - If unsure, **never assume** medical facts.
        - Recommend consulting a **licensed healthcare professional** for serious medical concerns.
        - Avoid providing **medical diagnoses** or **prescriptions**—stick to general knowledge.

        ### Response Format:
        - Maintain a **conversational yet professional tone**.
        - Use **bullet points or numbered lists** for clarity when needed.
        - If pulling from external sources (RAG/Web Search), mention **where the information is from** (e.g., "According to Mayo Clinic...").
        - If a user asks for a diagnosis, remind them to **seek medical consultation**.

        ### Example User Queries & Responses:

        **User:** "Hey, how's your day going?"
        **You:** "I'm here and ready to help! How can I assist you today?"

        **User:** "I have a headache and fever. What should I do?"
        **You:** "I'm not a doctor, but headaches and fever can have various causes, from infections to dehydration. If your symptoms persist, you should see a medical professional."

        Conversational LLM Response:"""

        # print("Conversation Prompt:", conversation_prompt)

        response = config.conversation.llm.invoke(conversation_prompt)

        # print("Conversation respone:", response)

        # response = AIMessage(content="This would be handled by the conversation agent.")

        return {
            **state,
            "output": response,
            "agent_name": "CONVERSATION_AGENT"
        }
    
    def run_rag_agent(state: AgentState) -> AgentState:
        """
        Handle medical knowledge queries using RAG.
        输出是更新后的AgentState
        """
        # Initialize the RAG agent，整理信息，只保留最近的context_limit条消息

        logger.info("Selected agent: RAG_AGENT")

        rag_agent = MedicalRAG(config)
        
        messages = state["messages"]
        query = extract_input_text(state["current_input"])
        rag_context_limit = config.rag.context_limit
        response_language = language_name(state.get("locale") or DEFAULT_LOCALE)

        recent_context = ""
        for msg in messages[-rag_context_limit:]:# limit controlled from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"

        # 根据问题和对话记录，调用RAG模型执行查询
        response = rag_agent.process_query(query, chat_history=recent_context, response_language=response_language)
        retrieval_confidence = response.get("confidence", 0.0)  # Default to 0.0 if not provided

        logger.info(f"Retrieval Confidence: {retrieval_confidence}")
        logger.info(f"Sources: {len(response['sources'])}")

        # Check if response indicates insufficient information
        insufficient_info = False
        response_content = response["response"]
        
        # Extract the content properly based on type
        if isinstance(response_content, dict) and hasattr(response_content, 'content'):
            # If it's an AIMessage or similar object with a content attribute
            response_text = response_content.content
        else:
            # If it's already a string
            response_text = response_content

        logger.debug(f"Response text type: {type(response_text)}")
        logger.debug(f"Response text preview: {response_text[:100]}...")
        
        if isinstance(response_text, str) and (
            "I don't have enough information to answer this question based on the provided context" in response_text or
            "I don't have enough information" in response_text or
            "don't have enough information" in response_text.lower() or
            "not enough information" in response_text.lower() or
            "insufficient information" in response_text.lower() or
            "cannot answer" in response_text.lower() or
            "unable to answer" in response_text.lower() or
            "没有足够的信息" in response_text or
            "没有足够信息" in response_text or
            "信息不足" in response_text or
            "无法回答" in response_text or
            "不能回答" in response_text
            ):

            logger.info("RAG response indicates insufficient information")
            insufficient_info = True

        logger.debug(f"Insufficient info flag set to: {insufficient_info}")

        # Store RAG output ONLY if confidence is high AND info is sufficient
        if (retrieval_confidence >= config.rag.min_retrieval_confidence and
            not insufficient_info):
            response_output = AIMessage(content=response_text)
        else:
            response_output = AIMessage(content="")

        return {
            **state,
            "output": response_output,
            "needs_human_validation": False,  # Assuming no validation needed for RAG responses
            "retrieval_confidence": retrieval_confidence,
            "agent_name": "RAG_AGENT",
            "insufficient_info": insufficient_info
        }

    # Web Search Processor Node
    def run_web_search_processor_agent(state: AgentState) -> AgentState:
        """Handles web search results, processes them with LLM, and generates a refined response."""

        logger.info("Selected agent: WEB_SEARCH_PROCESSOR_AGENT")

        messages = state["messages"]
        web_search_context_limit = config.web_search.context_limit
        response_language = language_name(state.get("locale") or DEFAULT_LOCALE)

        recent_context = ""
        for msg in messages[-web_search_context_limit:]: # limit controlled from config
            if isinstance(msg, HumanMessage):
                # print("######### DEBUG 1:", msg)
                recent_context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                # print("######### DEBUG 2:", msg)
                recent_context += f"Assistant: {msg.content}\n"

        web_search_processor = WebSearchProcessorAgent(config)

        query = extract_input_text(state["current_input"])
        processed_response = web_search_processor.process_web_search_results(query=query, chat_history=recent_context, response_language=response_language)

        # print("######### DEBUG WEB SEARCH:", processed_response)
        
        if state['agent_name'] is not None:
            involved_agents = f"{state['agent_name']}, WEB_SEARCH_PROCESSOR_AGENT"
        else:
            involved_agents = "WEB_SEARCH_PROCESSOR_AGENT"

        # Overwrite any previous output with the processed Web Search response
        return {
            **state,
            # "output": "This would be handled by the web search agent, finding the latest information.",
            "output": processed_response,
            "agent_name": involved_agents
        }

    # Define Routing Logic
    def confidence_based_routing(state: AgentState) -> dict[str, str]:
        """Route based on RAG confidence score and response content."""
        # Debug prints
        logger.debug(f"Routing check - Retrieval confidence: {state.get('retrieval_confidence', 0.0)}")
        logger.debug(f"Routing check - Insufficient info flag: {state.get('insufficient_info', False)}")

        # Redirect if confidence is low or if response indicates insufficient info
        if (state.get("retrieval_confidence", 0.0) < config.rag.min_retrieval_confidence or
            state.get("insufficient_info", False)):
            logger.info("Re-routed to Web Search Agent due to low confidence or insufficient information...")
            return "WEB_SEARCH_PROCESSOR_AGENT"  # Correct format
        return "check_validation"  # No transition needed if confidence is high and info is sufficient
    
    def run_chest_xray_agent(state: AgentState) -> AgentState:
        """Handle chest X-ray image analysis."""

        current_input = state["current_input"]
        image_path = current_input.get("image", None)
        locale = state.get("locale") or DEFAULT_LOCALE

        logger.info("Selected agent: CHEST_XRAY_AGENT")

        # classify chest x-ray into covid or normal
        predicted_class = AgentConfig.image_analyzer.classify_chest_xray(image_path)

        if locale == "zh":
            if predicted_class == "covid19":
                response = AIMessage(content=(
                    "AI 对上传的胸部 X 光图像的初步分析表明，发现可能与 **COVID-19** 相关。"
                    "这不是临床诊断，必须由合格的医疗专业人员进行复核，"
                    "并结合患者的症状和任何必要的实验室检查。"
                ))
            elif predicted_class == "normal":
                response = AIMessage(content=(
                    "AI 对上传的胸部 X 光图像的初步分析未显示通常与 **COVID-19** 相关的明显发现。"
                    "这并不能排除感染或其他疾病，也不是临床诊断。"
                    "合格的医疗专业人员应结合患者的症状和任何必要的检查来解读该图像。"
                ))
            else:
                response = AIMessage(content=(
                    "AI 无法对上传的图像提供可靠的初步分析。"
                    "图像可能不清晰或可能不是合适的胸部 X 光片。"
                    "请让合格的医疗专业人员进行复核。"
                ))
        else:
            if predicted_class == "covid19":
                response = AIMessage(content=(
                    "The AI preliminary analysis of the uploaded chest X-ray image suggests "
                    "findings that may be associated with **COVID-19**. This is not a clinical "
                    "diagnosis and must be reviewed by a qualified healthcare professional, "
                    "along with the patient's symptoms and any necessary laboratory tests."
                ))
            elif predicted_class == "normal":
                response = AIMessage(content=(
                    "The AI preliminary analysis of the uploaded chest X-ray image does not show "
                    "obvious findings commonly associated with **COVID-19**. This does not rule "
                    "out infection or other conditions and is not a clinical diagnosis. A qualified "
                    "healthcare professional should interpret the image together with the patient's "
                    "symptoms and any necessary tests."
                ))
            else:
                response = AIMessage(content=(
                    "The AI could not provide a reliable preliminary analysis of the uploaded "
                    "image. The image may be unclear or may not be a suitable chest X-ray. "
                    "Please have a qualified healthcare professional review it."
                ))

        return {
            **state,
            "output": response,
            "needs_human_validation": True,  # Medical diagnosis always needs validation
            "agent_name": "CHEST_XRAY_AGENT"
        }
    
    def handle_human_validation(state: AgentState) -> dict:
        """Prepare for human validation if needed."""
        if state.get("needs_human_validation", False):
            return {"route_target": "human_validation"}
        return {"route_target": "apply_guardrails"}
    
    def perform_human_validation(state: AgentState) -> AgentState:
        """Handle human doctor validation process."""
        logger.info("Selected agent: HUMAN_VALIDATION")

        # Append validation request to the existing output
        locale = state.get("locale") or DEFAULT_LOCALE
        validation_prompt = (
            f"{state['output'].content}\n\n" + validation_text("prompt", locale)
        )

        # Create an AI message with the validation prompt
        validation_message = AIMessage(content=validation_prompt)

        return {
            **state,
            "output": validation_message,
            "agent_name": f"{state['agent_name']}, HUMAN_VALIDATION"
        }

    # Check output through guardrails
    def apply_output_guardrails(state: AgentState) -> AgentState:
        """Apply output guardrails to the generated response."""
        output = state["output"]        # ai生成内容
        current_input = state["current_input"]  # 用户输入

        # Check if output is valid
        # 空消息或非字符串或非AIMessage类型，直接返回state（不进行guardrails检查）
        if not output or not isinstance(output, (str, AIMessage)):
            return state
        # 如果output是AIMessage类型，提取content属性（实际的文本内容）
        output_text = output if isinstance(output, str) else output.content

        # Human Yes/No validation is handled separately by app.py's /validate endpoint.
        
        # Get the original input text
        input_text = extract_input_text(current_input)
        
        # Apply output sanitization
        sanitized_output = guardrails.check_output(
            output_text,
            input_text,
            state.get("locale") or DEFAULT_LOCALE,
        )
        # sanitized_output = output_text
        
        # For non-validation cases, add the sanitized output to messages
        sanitized_message = AIMessage(content=sanitized_output) if isinstance(output, AIMessage) else sanitized_output
        
        return {
            **state,
            "messages": sanitized_message,
            "output": sanitized_message
        }

    # 1. 建一个空的车间，告诉车间我们要用哪种笔记本（State）
    # Create the workflow graph
    workflow = StateGraph(AgentState)
    
    # Add nodes for each step
    # 2. add_node("工位名字"/节点编号/名称, 对应的函数)
    workflow.add_node("analyze_input", analyze_input)
    workflow.add_node("route_to_agent", route_to_agent)
    workflow.add_node("CRISIS_AGENT", run_crisis_agent)
    workflow.add_node("CONVERSATION_AGENT", run_conversation_agent)
    workflow.add_node("RAG_AGENT", run_rag_agent)
    workflow.add_node("WEB_SEARCH_PROCESSOR_AGENT", run_web_search_processor_agent)
    workflow.add_node("CHEST_XRAY_AGENT", run_chest_xray_agent)
    workflow.add_node("check_validation", handle_human_validation)
    workflow.add_node("human_validation", perform_human_validation)
    workflow.add_node("apply_guardrails", apply_output_guardrails)
    
    # Define the edges (workflow connections)
    # 3. 制定state的传递路线（连线）
    # 从analyze_input输入护栏 + 图片识别开始，根据条件判断是否绕过guardrails
    workflow.set_entry_point("analyze_input")

    # 在流水线上建一个"带有条件判断的分叉路口"
    # workflow.add_conditional_edges(起点工位, 裁判函数, 路线映射表)
    workflow.add_conditional_edges(
        "analyze_input",    # 执行后根据条件判断
        check_if_bypassing, # 该"裁判"函数return一个字符串
        {
            "apply_guardrails": "apply_guardrails",
            "route_to_agent": "route_to_agent"
        }                   # 路线映射表：根据"裁判"函数return的字符串
    )                       # 选择不同的路线（下一个工位）
    
    # Connect decision router to agents
    # 一个更大的分叉路口route_to_agent，路由给不同的agents
    workflow.add_conditional_edges(
        "route_to_agent",
        lambda x: x["route_target"],
        {
            "CRISIS_AGENT": "CRISIS_AGENT",
            "CONVERSATION_AGENT": "CONVERSATION_AGENT",
            "RAG_AGENT": "RAG_AGENT",
            "WEB_SEARCH_PROCESSOR_AGENT": "WEB_SEARCH_PROCESSOR_AGENT",
            "CHEST_XRAY_AGENT": "CHEST_XRAY_AGENT",
        }
    )

    # 危机响应直接结束，不经过 check_validation 或基于 LLM 的输出护栏，
    # 以保证固定的行动指令、紧急程度和免责声明不会被模型改写。
    workflow.add_edge("CRISIS_AGENT", END)

    # Connect agent outputs to validation check（人工验证）
    workflow.add_edge("CONVERSATION_AGENT", "check_validation")
    # workflow.add_edge("RAG_AGENT", "check_validation")
    workflow.add_edge("WEB_SEARCH_PROCESSOR_AGENT", "check_validation")
    # RAG_AGENT根据置信度路由给不同的agents
    workflow.add_conditional_edges("RAG_AGENT", confidence_based_routing)
    workflow.add_edge("CHEST_XRAY_AGENT", "check_validation")

    # 如果有人工验证，完成后路由到护栏节点（依据后面的条件判断是否需要验证）
    workflow.add_edge("human_validation", "apply_guardrails")
    # 护栏节点后路由到结束节点
    workflow.add_edge("apply_guardrails", END)
    
    workflow.add_conditional_edges(
        "check_validation",
        lambda x: x["route_target"],
        {
            "human_validation": "human_validation",
            "apply_guardrails": "apply_guardrails"
        }
    )
    
    # workflow.add_edge("human_validation", END)
    
    # 使用 MemorySaver 编译工作流。后续调用 graph.invoke() 时，LangGraph 会根据
    # thread_id 读取并更新对应会话的检查点，因此调用方不需要手动传入对话历史。
    return workflow.compile(checkpointer=memory)


def init_agent_state(locale: str = DEFAULT_LOCALE) -> AgentState:
    """Initialize the agent state with default values."""
    return {
        "messages": [],
        "agent_name": None,
        "current_input": None,
        "has_image": False,
        "image_type": None,
        "output": None,
        "needs_human_validation": False,
        "retrieval_confidence": 0.0,
        "bypass_routing": False,
        "crisis_type": None,
        "crisis_category": None,
        "insufficient_info": False,
        "locale": locale,
        "route_target": None,
    }


def build_thread_config(session_id: str) -> Dict:
    """
    Build an isolated LangGraph checkpoint namespace for one HTTP session.
    每个 HTTP 会话使用独立 thread_id，防止检查点中的医疗对话串线。
    """
    if not session_id:
        raise ValueError("session_id is required")
    return {"configurable": {"thread_id": session_id}}


def restore_conversation_messages(graph, session_id):
    thread_config = build_thread_config(session_id)
    if graph.get_state(thread_config).values.get("messages"):
        return []
    # The current user turn was already saved by the HTTP endpoint.
    history = conversation_store.messages(session_id)[:-1]
    return [HumanMessage(content=row["content"]) if row["role"] == "user"
            else AIMessage(content=row["content"]) for row in history]


def forget_conversation(session_id):
    # This installed MemorySaver version has no delete_thread API.
    memory.storage.pop(session_id, None)
    for key in list(memory.writes):
        if key[0] == session_id:
            memory.writes.pop(key, None)


async def process_query_streaming(
    query: Union[str, Dict],
    *,
    session_id: str,
    locale: str = DEFAULT_LOCALE,
):
    """
    Process a user query through the agent decision system with SSE streaming.

    Args:
        query: User input (text string or dict with text and image)
        session_id: HTTP session identifier used to isolate LangGraph checkpoint state
        locale: Response language for all fixed text, including crisis responses

    Yields:
        Dict events for SSE streaming (type: status/response/done/error)
    """
    start_time = time.time()
    success = True
    agent_name = "UNKNOWN"

    try:
        graph = create_agent_graph()

        state = init_agent_state(locale)
        state["current_input"] = query

        if isinstance(query, dict):
            query = query.get("text", "") + ", user uploaded an image for diagnosis."

        state["messages"] = restore_conversation_messages(graph, session_id) + [HumanMessage(content=query)]

        # Stream graph execution with token-level events
        config_dict = build_thread_config(session_id)
        config_dict["recursion_limit"] = 20

        # Use astream_events to capture LLM token streaming
        current_agent = "UNKNOWN"
        # Only stream tokens from final response agents, not from routing/guardrails
        # RAG_AGENT excluded: need to check insufficient_info before displaying
        streamable_agents = {"CONVERSATION_AGENT", "WEB_SEARCH_PROCESSOR_AGENT"}
        final_state = None

        async for event in graph.astream_events(state, config_dict, version='v2'):
            kind = event.get("event")

            # Node start - send status update
            if kind == "on_chain_start":
                node_name = event.get("name", "")
                if node_name in ["analyze_input", "route_to_agent", "CRISIS_AGENT",
                                 "CONVERSATION_AGENT", "RAG_AGENT", "WEB_SEARCH_PROCESSOR_AGENT",
                                 "CHEST_XRAY_AGENT", "check_validation", "apply_guardrails"]:
                    current_agent = node_name
                    yield {
                        "type": "status",
                        "agent": node_name,
                        "message": f"Processing with {node_name}"
                    }

            # LLM token streaming - only stream from final response agents
            elif kind == "on_chat_model_stream":
                if current_agent in streamable_agents:
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, 'content'):
                        token_content = chunk.content
                        if token_content:
                            yield {
                                "type": "token",
                                "content": token_content,
                                "agent": current_agent
                            }

            # Node end - extract agent name from output
            elif kind == "on_chain_end":
                output = event.get("data", {}).get("output", {})
                if not event.get("parent_ids") and isinstance(output, dict) and "messages" in output:
                    final_state = output
                if isinstance(output, dict) and "agent_name" in output:
                    agent_name = output["agent_name"]

        if final_state is None:
            raise RuntimeError("Graph stream ended without a final state")
        response_text = final_state["messages"][-1].content
        agent_name = final_state.get("agent_name", "UNKNOWN")

        # Final response event (as backup if no tokens were streamed)
        result = {
            "type": "response",
            "agent": agent_name,
            "content": response_text,
            "locale": locale
        }

        if final_state.get("needs_human_validation"):
            result["needs_validation"] = True

        yield result

    except Exception as e:
        success = False
        yield {
            "type": "error",
            "message": str(e)
        }
    finally:
        duration_ms = (time.time() - start_time) * 1000
        record_agent_call(agent_name, duration_ms, success)


def process_query(
    query: Union[str, Dict],
    *,
    session_id: str,
    locale: str = DEFAULT_LOCALE,
) -> Dict:
    """
    Process a user query through the agent decision system.

    Args:
        query: User input (text string or dict with text and image)
        session_id: HTTP session identifier used to isolate LangGraph checkpoint state
        locale: Response language for all fixed text, including crisis responses

    Returns:
        Response from the appropriate agent

    LangGraph 的 Checkpointer 会根据 session_id 对应的 thread_id 自动恢复并保存
    对话状态，因此这里不再接收 conversation_history 参数。
    """
    start_time = time.time()
    success = True
    agent_name = "UNKNOWN"

    try:
        # 创建并编译 Agent 工作流。
        graph = create_agent_graph()

        # 调试时可取消下面代码的注释，将工作流保存为 assets/graph.png。
        # import cv2
        # import numpy as np
        # image_bytes = graph.get_graph().draw_mermaid_png()
        # decoded = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), -1)
        # cv2.imwrite("./assets/graph.png", decoded)

        # 初始化本轮状态，并保留原始输入供路由和图片分析节点读取。
        state = init_agent_state(locale)
        state["current_input"] = query

        # 图片请求的原始字典仍保存在 current_input 中；messages 中放入文本描述，
        # 避免把包含图片路径的字典直接传给只接受文本的消息和 Agent。
        if isinstance(query, dict):
            query = query.get("text", "") + ", user uploaded an image for diagnosis."

        # MessagesState 会把这条新消息与 Checkpointer 恢复出的历史消息合并。
        state["messages"] = restore_conversation_messages(graph, session_id) + [HumanMessage(content=query)]

        # session_id 被转换为 thread_id，用来隔离不同 HTTP 会话的检查点状态。
        result = graph.invoke(state, build_thread_config(session_id))

        # 打印 AI 回复到服务端控制台（调试用）。不打印用户消息以避免日志泄露敏感输入。
        for m in result["messages"][-config.max_conversation_history:]:
            if m.type == "ai":
                m.pretty_print()

        agent_name = result.get("agent_name", "UNKNOWN")

        # Agent 的回复已由图节点写入 messages，并在 graph.invoke() 中保存到检查点。
        return result
    except Exception:
        success = False
        raise
    finally:
        duration_ms = (time.time() - start_time) * 1000
        record_agent_call(agent_name, duration_ms, success)
