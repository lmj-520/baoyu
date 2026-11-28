from typing import Annotated

from fastapi import Request
from fastapi.params import Depends, Header
from fastapi.routing import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.infra.database import get_session
from app.modules.chat_thread.schemas import (
    ChatHistoryResponse,
    ChatThreadCreate,
    ChatThreadResponse,
)
from app.modules.chat_thread.service import ChatThreadService

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/chat-threads", tags=["会话管理的接口"])


def get_service(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    # 查历史消息要从Agent的状态快照里取，所以需要拿到app.state.agent
    agent = getattr(request.app.state, "agent", None)
    service = ChatThreadService(session, agent)
    yield service


@router.post("", response_model=ChatThreadResponse)
async def create_chat_thread(
        request: ChatThreadCreate,
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatThreadService = Depends(get_service)
):
    """创建会话"""
    chat_thread = await service.add(user_id, request.title)

    # 打印创建会话的返回值
    logger.info(
        "创建会话接口返回",
        user_id=user_id,
        result={
            "id": str(chat_thread.id),
            "title": chat_thread.title,
            "created_at": chat_thread.created_at.isoformat(),
            "updated_at": chat_thread.updated_at.isoformat(),
        },
    )

    return chat_thread


@router.get("", response_model=list[ChatThreadResponse])
async def list_by_user(
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatThreadService = Depends(get_service)
):
    """查询会话列表"""
    return await service.list_by_user(user_id)


@router.delete("/{thread_id}", status_code=204)
async def remove(
        thread_id: str,
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatThreadService = Depends(get_service)
):
    """删除会话"""
    await service.remove(user_id, thread_id)


@router.patch("/{thread_id}", response_model=ChatThreadResponse)
async def rename(
        thread_id: str,
        request: ChatThreadCreate,
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatThreadService = Depends(get_service)
):
    """重命名会话"""
    return await service.rename(user_id, thread_id, request.title)


@router.get("/{thread_id}/messages", response_model=ChatHistoryResponse)
async def get_chat_history(
        thread_id: str,
        user_id: Annotated[int, Header(alias="x-user-id")],
        service: ChatThreadService = Depends(get_service)
):
    """查询当前用户的指定会话的历史消息"""
    return await service.get_chat_history(user_id, thread_id)
