"""测试 .env 中配置的模型是否可用"""
import unittest

from config import Config


class TestModelAvailability(unittest.TestCase):
    """验证配置的 chat_model 和 embedding_model 能正常响应"""

    def test_chat_model_is_available(self):
        """chat_model 应该能处理简单消息"""
        config = Config()
        llm = config.conversation.llm
        response = llm.invoke("hi")
        self.assertIsNotNone(response.content)
        self.assertGreater(len(response.content), 0)

    def test_embedding_model_is_available(self):
        """embedding_model 应该能生成正确维度的向量"""
        config = Config()
        embeddings = config.rag.embedding_model
        vector = embeddings.embed_query("test")
        self.assertEqual(len(vector), config.rag.embedding_dim)


if __name__ == "__main__":
    unittest.main()
