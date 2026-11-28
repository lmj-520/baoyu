import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging,get_logger
from app.core.config import (
    settings,
    get_logging_settings,
    get_database_settings,
    get_model_settings,
)

log_cfg = get_logging_settings()
db_cfg = get_database_settings()
model_cfg = get_model_settings()


configure_logging(log_cfg.level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """初始化生命周期钩子：启动时准备资源，关闭时释放资源。"""
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer
    from app.agents.orchestrator import init_insurance_agent
    try:
        # 1.初始化数据库连接池
        await check_database()
        # 2.初始化Checkpointer（会话状态存储）
        checkpointer = await init_checkpointer()
        # 3.初始化Agent,并将其保存在FastAPI的全局State中，一切进入FastAPI的请求都共享这个State
        app.state.agent = await init_insurance_agent(checkpointer)
        yield
    finally:
        logger.info("应用关闭中...")
        # 4.关闭数据库连接池
        await close_database()
        # 5.关闭Checkpointer连接池
        await close_checkpointer()


app = FastAPI(
    title=settings.name,
    debug=settings.debug,
    lifespan=lifespan
)


from app.modules.product.router import router as product_router
from app.modules.chat_thread.router import router as chat_thread_router
from app.modules.chat.router import router as chat_router
app.include_router(chat_router)
app.include_router(chat_thread_router)
app.include_router(product_router)

@app.exception_handler(ApplicationError)
def handle_exception(request: Request, exc: ApplicationError):
    """业务异常统一处理：返回标准错误格式，而不是500+traceback。"""
    logger.error(f"处理异常, 请求路径: {request.url}, 异常信息: {exc}")
    return JSONResponse(
        status_code=exc.status_code,  # http状态码
        content={
            "code": exc.code,        # 错误码， error_code
            "message": exc.message     # 错误消息，error_message
        }
    )


@app.get("/healthy",summary="检测接口")
async def health_check()->dict[str, str]:
    logger.info("接口完成")
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
