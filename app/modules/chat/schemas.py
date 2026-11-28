from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """基础对话请求"""

    thread_id: UUID
    message: str = Field(default="", min_length=0)
    # 前端在「方案确认」环节会带上用户的决策（approve/reject）
    decision: dict | None = None
