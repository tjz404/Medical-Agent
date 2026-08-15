"""JSON 问答数据集解析器"""

import logging
from typing import List

from langchain.schema import Document


class JsonQAParser:
    """解析 JSON 格式的问答数据集（如 Huatuo-26M）"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def parse_huatuo_batch(self, batch: dict) -> List[Document]:
        """
        解析 Huatuo 数据集的一个批次

        Huatuo 格式: {'questions': [[[q1]], [[q2]], ...], 'answers': [a1, a2, ...]}

        Args:
            batch: HuggingFace 数据集的批次，包含 'questions' 和 'answers'

        Returns:
            Document 列表
        """
        documents = []
        questions_batch = batch['questions']
        answers_batch = batch['answers']

        for idx, (qs, answer) in enumerate(zip(questions_batch, answers_batch)):
            # Huatuo questions 是嵌套列表 [[question]]，取第一个问题
            question = qs[0][0] if isinstance(qs, list) and len(qs) > 0 and len(qs[0]) > 0 else str(qs)

            # 格式化为检索友好的文本
            content = f"问题：{question}\n\n答案：{answer}"

            doc = Document(
                page_content=content,
                metadata={
                    "source": "huatuo_encyclopedia",
                    "question": question,
                    "doc_id": f"huatuo_enc_{idx}",
                    "type": "qa_pair"
                }
            )
            documents.append(doc)

        return documents

    def parse_qa_pairs(self, questions: List[str], answers: List[str]) -> List[Document]:
        """
        解析简单的问答对列表（通用格式）

        Args:
            questions: 问题列表
            answers: 答案列表

        Returns:
            Document 列表
        """
        documents = []

        for idx, (q, a) in enumerate(zip(questions, answers)):
            content = f"问题：{q}\n\n答案：{a}"

            doc = Document(
                page_content=content,
                metadata={
                    "source": "qa_dataset",
                    "question": q,
                    "doc_id": f"qa_{idx}",
                    "type": "qa_pair"
                }
            )
            documents.append(doc)

        return documents
