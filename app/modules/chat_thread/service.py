from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.modules.chat_thread.exceptions import ChatThreadNotFound
from app.modules.chat_thread.models import ChatThread
from app.modules.chat_thread.repository import ChatThreadRepository
from app.modules.chat_thread.schemas import ChatHistoryResponse, ChatMessageResponse

logger = get_logger(__name__)


class ChatThreadService:

    def __init__(self, session: AsyncSession, agent: CompiledStateGraph | None = None):
        self.session = session
        self.agent = agent
        self.repository = ChatThreadRepository(self.session)

    async def add(self, user_id: int, title: str) -> ChatThread:
        # 用上下文管理，开启事务，运行完成自动commit，出现异常自动rollback
        async with self.session.begin():
            # 创建对象，对象映射到数据库一条数据
            chat_thread = ChatThread(user_id=user_id, title=title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)
            # 立即发送 INSERT，拿到数据库生成的 id 和时间戳
            await self.session.flush()
            await self.session.refresh(chat_thread)

            logger.info(
                "创建会话成功",
                user_id=user_id,
                thread_id=str(chat_thread.id),
                title=chat_thread.title,
            )

            return chat_thread

    async def list_by_user(self, user_id: int) -> list[ChatThread]:
        threads = await self.repository.list_by_user_id(user_id)
        logger.info("查询会话列表", user_id=user_id, count=len(threads))
        return threads

    async def remove(self, user_id: int, thread_id: str):
        async with self.session.begin():
            # 1.查询会话，校验会话是否属于当前用户
            chat_thread = await self.repository.required_owner(user_id, thread_id)
            if not chat_thread:
                raise ChatThreadNotFound()
            # 2.删除会话
            await self.agent.checkpointer.adelete_thread(thread_id)
            await self.repository.delete(chat_thread)
            logger.info("删除会话成功", user_id=user_id, thread_id=thread_id)

    async def rename(self, user_id: int, thread_id: str, title: str) -> ChatThread:
        async with self.session.begin():
            # 1.查询会话，校验会话是否属于当前用户
            chat_thread = await self.repository.required_owner(user_id, thread_id)
            if not chat_thread:
                raise ChatThreadNotFound()
            # 2.修改标题
            chat_thread.title = title
            # 3.刷新数据
            await self.session.flush()
            await self.session.refresh(chat_thread)
            logger.info(
                "重命名会话成功",
                user_id=user_id,
                thread_id=thread_id,
                title=chat_thread.title,
            )
            # 4.返回
            return chat_thread

    async def get_chat_history(self, user_id: int, thread_id: str) -> ChatHistoryResponse:
        # 1.校验当前会话是否属于当前用户
        chat_thread = await self.repository.required_owner(user_id, thread_id)
        if not chat_thread:
            raise ChatThreadNotFound()

        # 2.从Agent的状态快照里取历史消息（LangGraph 的 checkpointer 存着）
        config = {"configurable": {"thread_id": thread_id}}
        state_snapshot = await self.agent.aget_state(config)

        # 3.把消息转换成前端要的格式
        messages = []
        for message in state_snapshot.values.get('messages', []):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue

            if message.text:
                messages.append(ChatMessageResponse(role=role, content=message.text))

        return ChatHistoryResponse(thread_id=thread_id, messages=messages)
