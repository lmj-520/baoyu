from langchain_milvus import Milvus, BM25BuiltInFunction

from app.core.config import settings
from app.rag.embeddings import DashScopeEmbeddings
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import ParentChunkRetriever

# 1.初始化向量模型
embeddings = DashScopeEmbeddings(
    model=settings.rag.embedding_model,
    api_key=settings.llm.dashscope_api_key,
    dimensions=settings.rag.embedding_dimensions,
)

# 2、初始化 VectorStore，会自动创建Collection
vector_store = Milvus(
    embedding_function=embeddings,
    collection_name=settings.rag.collection_name,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri": settings.rag.milvus_url},
    auto_id=True,
    # 必须开启动态字段：product_id / parent_id 存在 metadata 里，
    # 关闭的话这两个字段不会入库，检索时的 expr 过滤（product_id == x）会失效
    enable_dynamic_field=True,
)

# 3.创建Pipeline
rag_pipeline = RAGPipeline(vector_store)

# 4.创建Retriever
retriever = ParentChunkRetriever(vector_store)


# 5.关闭资源
def close_rag():
    rag_pipeline.close()
    vector_store.client.close()

__all__ = ['pipeline', 'retriever', 'close_rag']
