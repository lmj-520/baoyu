"""RAG 知识库构建脚本。

读取 products 表，把每个产品对应的保险条款 PDF 解析、切分后写入：
- 子块（500字）→ Milvus 向量库（用于检索）
- 父块（章节）→ PostgreSQL parent_chunks 表（检索命中后回查完整条款）

用法：
    # 试跑：只处理前 2 个产品
    python scripts/ingest_rag.py --limit 2

    # 只处理某个险种
    python scripts/ingest_rag.py --category 重疾险

    # 全量
    python scripts/ingest_rag.py
"""

import argparse
import asyncio
import sys
from pathlib import Path

# 允许以脚本方式运行：把项目根加入 sys.path
APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from langchain_milvus import BM25BuiltInFunction, Milvus
from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.embeddings import DashScopeEmbeddings
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

KB_DIR = APP_ROOT / "data" / "raw" / "kb"


async def load_products(limit: int | None, category: str | None) -> list[Product]:
    """查询待入库的产品列表。"""
    async with AsyncSessionFactory() as session:
        query = select(Product).where(Product.status == "active")
        if category:
            query = query.where(Product.category == category)
        query = query.order_by(Product.id.asc())
        if limit:
            query = query.limit(limit)

        result = await session.scalars(query)
        return list(result.all())


def check_clause_files(products: list[Product]) -> list[Product]:
    """过滤掉条款文件不存在的产品，并打印统计。"""
    available = set()
    if KB_DIR.exists():
        available = {p.name for p in KB_DIR.glob("*.pdf")}

    usable, missing = [], []
    for product in products:
        if product.clause_name in available:
            usable.append(product)
        else:
            missing.append(product)

    if missing:
        logger.warning(f"跳过 {len(missing)} 个条款文件缺失的产品:")
        for product in missing:
            logger.warning(f"    {product.id} {product.name} -> {product.clause_name}")

    logger.info(f"条款文件目录: {KB_DIR}（共 {len(available)} 份 PDF）")
    logger.info(f"可入库产品 {len(usable)} 个，涉及 {len({p.clause_name for p in usable})} 份不同条款")

    return usable


async def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 知识库构建")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个产品（试跑用）")
    parser.add_argument("--category", default=None, help="只处理指定险种")
    parser.add_argument("--product-id", type=int, default=None, help="只处理指定产品")
    parser.add_argument("--dry-run", action="store_true", help="只检查条款文件，不实际入库")
    args = parser.parse_args()

    # 1.初始化EmbeddingModel（阿里百炼，替代 Ollama）
    embeddings = DashScopeEmbeddings(
        model=settings.rag.embedding_model,
        api_key=settings.llm.dashscope_api_key,
        dimensions=settings.rag.embedding_dimensions,
    )

    # 2.初始化VectorStore，会自动创建Collection
    vector_store = Milvus(
        embedding_function=embeddings,
        collection_name=settings.rag.collection_name,
        builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
        # product_id / parent_id 存在 metadata 中，必须开启动态字段才能入库
        enable_dynamic_field=True,
    )

    # 3.初始化Pipeline
    pipeline = RAGPipeline(vector_store)

    try:
        # 4.查询产品
        if args.product_id:
            async with AsyncSessionFactory() as session:
                product = await session.get(Product, args.product_id)
                products = [product] if product else []
        else:
            products = await load_products(args.limit, args.category)

        logger.info(f"查询到 {len(products)} 个产品")

        if not products:
            logger.warning("没有查到任何产品，检查 products 表是否有数据")
            return

        # 5.检查条款文件是否齐全
        products = check_clause_files(products)

        if not products:
            logger.warning("没有条款文件齐全的产品，终止")
            return

        if args.dry_run:
            logger.info("dry-run 模式，列出待处理产品后退出:")
            for product in products:
                logger.info(f"    {product.id} | {product.name} | {product.clause_name}")
            return

        # 6.逐个产品构建知识库
        succeeded, failed = [], []
        for index, product in enumerate(products, start=1):
            logger.info(f"[{index}/{len(products)}] 正在构建知识库: {product.name}...")
            try:
                await pipeline.ingest(product)
                logger.info(f"[{index}/{len(products)}] 完成: {product.name}")
                succeeded.append(product.name)
            except Exception as e:
                # 单个产品失败不中断整体流程
                logger.error(f"[{index}/{len(products)}] 失败: {product.name} -> {e}")
                failed.append((product.name, str(e)[:200]))

        logger.info(f"成功 {len(succeeded)} 个，失败 {len(failed)} 个")
        for name, err in failed:
            logger.error(f"  失败产品: {name} -> {err}")
        logger.info("RAG知识库构建完成✅")
    finally:
        pipeline.close()
        vector_store.client.close()


if __name__ == "__main__":
    asyncio.run(main())
