"""Configuration for the Multi-Agent Medical Chatbot."""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def create_chat_model(temperature):
    """Create a chat model through the OpenAI-compatible proxy."""
    return ChatOpenAI(
        model=os.getenv("chat_model", "[特价Pro]gpt-5.6-luna"),
        api_key=os.getenv("openai_api_key"),
        base_url=os.getenv("openai_base_url", "https://hk.chenmoai.cn/v1"),
        temperature=temperature,
    )


# 决策模型，温度 0.1
class AgentDecisoinConfig:
    def __init__(self):
        self.llm = create_chat_model(0.1)

# 会话模型，温度0.7
class ConversationConfig:
    def __init__(self):
        self.llm = create_chat_model(0.7)


class WebSearchConfig:
    def __init__(self):
        self.llm = create_chat_model(0.3)
        self.context_limit = 20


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
        self.embedding_model = OpenAIEmbeddings(
            model=os.getenv("embedding_model", "qwen3.7-text-embedding"),
            dimensions=self.embedding_dim,
            api_key=os.getenv("embedding_api_key", os.getenv("openai_api_key")),
            base_url=os.getenv("embedding_base_url", os.getenv("openai_base_url", "https://hk.chenmoai.cn/v1")),
            chunk_size=20,
            check_embedding_ctx_length=False,
        )
        self.llm = create_chat_model(0.3)
        self.summarizer_model = create_chat_model(0.5)
        self.chunker_model = create_chat_model(0.0)
        self.response_generator_model = create_chat_model(0.3)
        self.top_k = 5
        self.vector_search_type = "similarity"
        self.huggingface_token = os.getenv("HUGGINGFACE_TOKEN")
        self.reranker_model = "cross-encoder/ms-marco-TinyBERT-L-6"
        self.reranker_top_k = 3
        self.max_context_length = 8192
        self.include_sources = True
        self.min_retrieval_confidence = 0.40
        self.context_limit = 20


class MedicalCVConfig:
    def __init__(self):
        self.brain_tumor_model_path = "./agents/image_analysis_agent/brain_tumor_agent/models/brain_tumor_segmentation.pth"
        self.chest_xray_model_path = "./agents/image_analysis_agent/chest_xray_agent/models/covid_chest_xray_model.pth"
        self.skin_lesion_model_path = "./agents/image_analysis_agent/skin_lesion_agent/models/checkpointN25_.pth.tar"
        self.skin_lesion_segmentation_output_dir = "./uploads/skin_lesion_output"
        self.llm = create_chat_model(0.1)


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
            "SKIN_LESION_AGENT": True,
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
        self.ui = UIConfig()
        self.eleven_labs_api_key = os.getenv("ELEVEN_LABS_API_KEY")
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        self.max_conversation_history = 20
