from typing import Any

import dashscope
from langchain_core.embeddings import Embeddings


class DashScopeEmbeddings(Embeddings):
    """阿里百炼 text-embedding-v3 向量化封装。
    text-embedding-v3，维度同样是 1024，与 Milvus 中已建 collection 的向量维度一致。
    """

    # 阿里百炼 text-embedding-v3 单次请求最多 10 条，超出会报 InvalidParameter
    MAX_BATCH_SIZE = 10

    def __init__(
        self,
        model: str = "text-embedding-v3",
        api_key: str | None = None,
        dimensions: int = 1024,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.dimensions = dimensions

    def _embed(self, texts: list[str]) -> list[list[float]]:
        # 分批调用，每批最多 MAX_BATCH_SIZE 条
        batches = [
            texts[i : i + self.MAX_BATCH_SIZE]
            for i in range(0, len(texts), self.MAX_BATCH_SIZE)
        ]

        vectors: list[list[float]] = []
        for batch in batches:
            response = dashscope.TextEmbedding.call(
                model=self.model,
                input=batch,
                api_key=self.api_key,
                dimension=self.dimensions,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"DashScope embedding 调用失败: {response.status_code} {response.message}"
                )

            # 返回顺序按 index 排，避免批量调用时错位
            items = sorted(
                response.output["embeddings"], key=lambda item: item["text_index"]
            )
            vectors.extend(item["embedding"] for item in items)

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]
