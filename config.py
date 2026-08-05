"""Configuration for the Multi-Agent Medical Chatbot."""

import os
import threading

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


# 运行时配置覆盖层（优先级高于 .env）
_runtime_overrides = {}
_runtime_lock = threading.Lock()


def set_runtime_config(key: str, value: str):
    """Set a runtime configuration override."""
    with _runtime_lock:
        _runtime_overrides[key] = value


def get_runtime_config(key: str, default=None):
    """Get configuration value: runtime override > env var > default."""
    with _runtime_lock:
        if key in _runtime_overrides:
            return _runtime_overrides[key]
    return os.getenv(key, default)


def clear_runtime_overrides():
    """Clear all runtime configuration overrides."""
    with _runtime_lock:
        _runtime_overrides.clear()


def create_chat_model(temperature):
    """Create a chat model through the OpenAI-compatible proxy."""
    return ChatOpenAI(
        model=get_runtime_config("chat_model", "[特价Pro]gpt-5.6-luna"),
        api_key=get_runtime_config("openai_api_key"),
        base_url=get_runtime_config("openai_base_url", "https://hk.chenmoai.cn/v1"),
        temperature=temperature,
    )


# 决策模型，温度 0.1
class AgentDecisoinConfig:
    @property
    def llm(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.1)

# 会话模型，温度0.7
class ConversationConfig:
    @property
    def llm(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.7)


class WebSearchConfig:
    def __init__(self):
        self.context_limit = 20

    @property
    def llm(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.3)


class RAGConfig:
    def __init__(self):
        self.vector_db_type = "qdrant"
        # Confirm this value with the proxy before rebuilding the collection.
        self.embedding_dim = int(os.getenv("embedding_dim", "4096"))
        self.distance_metric = "Cosine"
        self.use_local = True
        self.vector_local_path = "./data/qdrant_db"
        self.doc_local_path = "./data/docs_db"
        self.parsed_content_dir = "./data/parsed_docs"
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = "medical_assistance_rag"
        self.chunk_size = 512
        self.chunk_overlap = 50
        self.top_k = 5
        self.vector_search_type = "similarity"
        self.huggingface_token = os.getenv("HUGGINGFACE_TOKEN")
        self.reranker_model = "cross-encoder/ms-marco-TinyBERT-L-6"
        self.reranker_top_k = 3
        self.max_context_length = 8192
        self.include_sources = True
        self.min_retrieval_confidence = 0.40
        self.context_limit = 20

    @property
    def embedding_model(self):
        """Lazily create embedding model so runtime config changes take effect."""
        return OpenAIEmbeddings(
            model=get_runtime_config("embedding_model", "qwen3.7-text-embedding"),
            dimensions=self.embedding_dim,
            api_key=get_runtime_config("embedding_api_key", get_runtime_config("openai_api_key")),
            base_url=get_runtime_config("embedding_base_url", get_runtime_config("openai_base_url", "https://hk.chenmoai.cn/v1")),
            chunk_size=20,
            check_embedding_ctx_length=False,
        )

    @property
    def llm(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.3)

    @property
    def summarizer_model(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.5)

    @property
    def chunker_model(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.0)

    @property
    def response_generator_model(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.3)


class MedicalCVConfig:
    def __init__(self):
        self.brain_tumor_model_path = "./agents/image_analysis_agent/brain_tumor_agent/models/brain_tumor_segmentation.pth"
        self.chest_xray_model_path = "./agents/image_analysis_agent/chest_xray_agent/models/covid_chest_xray_model.pth"

    @property
    def llm(self):
        """Lazily create LLM so runtime config changes take effect."""
        return create_chat_model(0.1)


class SpeechConfig:
    def __init__(self):
        self.eleven_labs_api_key = os.getenv("ELEVEN_LABS_API_KEY")
        self.eleven_labs_voice_id = "21m00Tcm4TlvDq8ikWAM"


class ValidationConfig:
    def __init__(self):
        self.require_validation = {
            "CONVERSATION_AGENT": False,
            "RAG_AGENT": False,
            "WEB_SEARCH_AGENT": False,
            "CHEST_XRAY_AGENT": True,
        }
        self.validation_timeout = 300
        self.default_action = "reject"


class APIConfig:
    def __init__(self):
        self.host = "0.0.0.0"
        self.port = 8000
        self.debug = True
        self.rate_limit = 10
        self.rate_limit_window_seconds = 60
        self.max_image_upload_size = 5
        self.max_audio_upload_size = 10
        self.max_speech_text_length = 5000


class EmergencyContactsConfig:
    """Deployment-level emergency contacts used by the fixed crisis responses.

    `region` gates everything: until a deployment declares which region it serves,
    the configured numbers are ignored and generic wording is used instead, so one
    region's emergency number is never shown to a user somewhere else.
    """

    def __init__(self):
        self.region = os.getenv("EMERGENCY_REGION", "").strip()
        self.emergency_service = os.getenv("EMERGENCY_SERVICE_CONTACT", "").strip()
        self.self_harm_hotline = os.getenv("SELF_HARM_CRISIS_CONTACT", "").strip()


class UIConfig:
    def __init__(self):
        self.theme = "light"
        self.enable_speech = True
        self.enable_image_upload = True


class Config:
    def __init__(self):
        self.agent_decision = AgentDecisoinConfig()
        self.conversation = ConversationConfig()
        self.rag = RAGConfig()
        self.medical_cv = MedicalCVConfig()
        self.web_search = WebSearchConfig()
        self.api = APIConfig()
        self.speech = SpeechConfig()
        self.validation = ValidationConfig()
        self.emergency_contacts = EmergencyContactsConfig()
        self.ui = UIConfig()
        self.eleven_labs_api_key = os.getenv("ELEVEN_LABS_API_KEY")
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        self.max_conversation_history = 20
