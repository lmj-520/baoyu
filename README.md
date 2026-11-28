# 保语 · 保险条款智能体（Baoyu Insurance Agent）

基于 **FastAPI + LangGraph + Milvus + PostgreSQL** 的保险条款智能问答系统。后端以 LangGraph 组织多意图工作流，通过「父子块 RAG」检索保险条款原文，并结合产品库数据给出可溯源的回答；前端为 React + Ant Design 保险商城。

> ⚠️ 本项目中的保险条款 PDF 属于第三方版权材料，**不随仓库分发**（已通过 `.gitignore` 排除 `data/` 目录）。请自行准备或从官方渠道获取。

---

## 功能概览

| 能力 | 说明 |
| --- | --- |
| 多意图路由 | LangGraph `StateGraph` + `Command(goto=...)`，区分闲聊 / 方案推荐 / 理赔 / 人工 / 兜底 |
| 条款 RAG 检索 | MinerU 解析 PDF → 大模型优化 Markdown → 按标题切父块、子块 500 字（重叠 50） |
| 混合向量检索 | Milvus 双向量（dense `text-embedding-v3` 1024 维 + sparse BM25 中文分词）+ 服务端 Rerank（失败自动降级） |
| 父子块回溯 | 子块命中 → PostgreSQL `parent_chunks` 取回章节级原文，避免碎片化答案 |
| 流式输出 | SSE（`text/event-stream`）逐 token 推送，LangGraph 中断点支持人工决策恢复 |
| 会话记忆 | LangGraph Postgres Checkpointer 与业务表 `chat_threads` 通过 `thread_id` 关联 |
| 产品库 | PostgreSQL `products` 表，工具调用按分类/关键词检索候选产品 |

---

## 技术栈

- **后端**：Python 3.11+、FastAPI、SQLAlchemy 2.0（async）、asyncpg、psycopg 3
- **Agent**：LangChain 1.x、LangGraph 1.x、langgraph-checkpoint-postgres
- **向量库**：Milvus 2.x（pymilvus + langchain-milvus）
- **模型**：阿里云百炼 OpenAI 兼容模式（`qwen3.8-flash`）、`text-embedding-v3`、`gte-rerank-v2`
- **文档解析**：MinerU（`mineru-open-sdk`）
- **前端**：React 18、TypeScript、Vite 6、Ant Design 5

---

## 目录结构

```
qy_Agent/
├── app/
│   ├── main.py              # FastAPI 入口 + lifespan 生命周期
│   ├── core/                # 配置、日志、异常
│   ├── common/              # Base 模型、通用 Schema
│   ├── infra/               # 数据库引擎、Checkpointer
│   ├── agents/              # LangGraph：路由 / 闲聊 / 保险顾问 / 工具
│   ├── rag/                 # 向量库、Pipeline、检索器、Embedding
│   └── modules/             # 业务模块：product / chat / chat_thread
├── scripts/
│   └── ingest_rag.py        # 保险条款入库脚本
├── frontend/                # React 前端
├── data/                    # 本地条款 PDF（不提交）
├── .env.example             # 配置模板
└── requirements.txt
```

---

## 快速开始

### 1. 环境要求

- Python 3.11+
- Node.js 18+
- PostgreSQL 14+、Milvus 2.4+（或 Milvus Standalone / Lite）

### 2. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

然后编辑 `.env`，至少填写：

| 变量 | 说明 |
| --- | --- |
| `DB_*` | PostgreSQL 连接信息（业务库与 Checkpointer 共用同一个库） |
| `DASHSCOPE_API_KEY` | 阿里百炼 API Key，用于对话、向量化、Rerank |
| `DEEPSEEK_API_KEY` | 兼容模式下的 API Key（当前与阿里 Key 同值） |
| `MINERU_TOKEN` | MinerU 平台 Token，用于解析条款 PDF |
| `MILVUS_HOST` / `MILVUS_PORT` | Milvus 地址 |

> `.env` 已被 `.gitignore` 排除，**切勿提交**。

### 4. 初始化数据库表

业务表（`products` / `chat_threads` / `parent_chunks`）以及 LangGraph Checkpointer 的四张表
（`checkpoints` / `checkpoint_blobs` / `checkpoint_writes` / `checkpoint_migrations`）
需要在 PostgreSQL 中先行创建。

### 5. 启动后端

```bash
python -m app.main
# 或
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

接口文档：<http://127.0.0.1:8001/docs>

> 注意：`/api/v1/chat` 是 SSE 流式接口，Swagger UI 不渲染 `text/event-stream`，请用 `curl -N` 或前端测试。

### 6. 启动前端

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

访问 <http://127.0.0.1:5173>，前端通过 Vite 代理把 `/api` 转发到 `127.0.0.1:8001`。

### 7. 导入保险条款到向量库

把条款 PDF 放到 `data/raw/kb/`（文件名需与 `products.clause_name` 一致），然后：

```bash
python -m scripts.ingest_rag --dry-run       # 只检查条款映射，不写库
python -m scripts.ingest_rag                 # 全量入库
python -m scripts.ingest_rag --category 重疾 --limit 3
```

---

## 主要接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthy` | 健康检查 |
| GET | `/api/v1/products` | 产品列表，支持 `?category=` |
| POST | `/api/v1/chat` | SSE 流式对话，请求头 `x-user-id` |
| POST | `/api/v1/chat-threads` | 创建会话 |
| GET | `/api/v1/chat-threads` | 会话列表 |
| PATCH | `/api/v1/chat-threads/{thread_id}` | 重命名会话 |
| DELETE | `/api/v1/chat-threads/{thread_id}` | 删除会话 |
| GET | `/api/v1/chat-threads/{thread_id}/messages` | 会话历史消息 |

---

## 实现要点

**双驱动同库**：业务表走 `asyncpg`（`postgresql+asyncpg://`），Checkpointer 走 `psycopg`（`postgresql://`）。两者连接池不可混用，URL 由 `settings.db.url` / `settings.db.checkpoint_url` 分别生成。

**Milvus 动态字段**：`vector_store` 必须开启 `enable_dynamic_field=True`，否则 `product_id` / `parent_id` 会被丢弃，导致按产品过滤失效、父子块断裂。

**阿里兼容模式结构化输出**：使用 `with_structured_output(RouteResult, method="function_calling")`，避免 `json_schema` 模式下 `parsed` 字段触发 Pydantic 序列化告警。

**父块排序**：先去重保序（`dict.fromkeys`）再回表，避免父块顺序被打乱导致答案段落错位。

**Rerank 降级**：Milvus 服务端 Rerank 需在服务端配置阿里云 Key，客户端传参无效会返回 401；检索器捕获异常后自动降级为普通混合检索。

---

## License

[MIT](LICENSE)
