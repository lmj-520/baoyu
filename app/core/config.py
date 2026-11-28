from pathlib import Path

from pydantic import Field, computed_field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

# 以当前文件为基准，找向上2级的父目录，也就是项目的根目录
APP_ROOT = Path(__file__).resolve().parents[2]

class EnvSettings(BaseSettings):
    """公共settings，配置.env文件位置"""
    model_config = SettingsConfigDict(
        env_file=(APP_ROOT / ".env",),
        env_file_encoding="utf-8",
        extra="ignore",  # settings中未定义的字段被忽略
    )

class AppSettings(EnvSettings):
    """应用相关设置"""
    name: str = Field(alias="APP_NAME")
    host: str = Field(alias="APP_HOST", default="127.0.0.1")
    port: int = Field(alias="APP_PORT", default=8001)
    debug: bool = Field(alias="APP_DEBUG", default=True, description="是否开启FastAPI的DEBUG模式")

class DatabaseSettings(EnvSettings):
    """数据库相关设置"""
    host: str = Field(alias="DB_HOST", default="localhost")
    port: int = Field(alias="DB_PORT", default=5432)
    name: str = Field(alias="DB_NAME", default="insurance")
    user: str = Field(alias="DB_USER", default="insurance")
    password: str = Field(alias="DB_PASSWORD", default="")
    echo: bool = Field(alias="DB_ECHO", default=False)
    pool_size: int = Field(alias="DB_POOL_SIZE", default=5)
    max_overflow: int = Field(alias="DB_MAX_OVERFLOW", default=10)
    pool_timeout: int = Field(alias="DB_POOL_TIMEOUT", default=30)
    pool_recycle: int = Field(alias="DB_POOL_RECYCLE", default=1800)

    def build_url(self, scheme: str):
        # 自动拼接URL路径
        return PostgresDsn.build(
            scheme=scheme,
            host=self.host,
            port=self.port,
            username=self.user,
            password=self.password,
            path=self.name,
        ).encoded_string()

    @computed_field
    @property
    def url(self) -> str:
        # 自动拼接URL路径
        return self.build_url("postgresql+asyncpg")

    @computed_field
    @property
    def checkpoint_url(self) -> str:
        # 自动拼接URL路径
        return self.build_url("postgresql")

class ModelSettings(EnvSettings):
    """模型相关设置"""
    api_key: str = Field(alias="DEEPSEEK_API_KEY", default="")
    chat_model: str = Field(alias="CHAT_MODEL", default="deepseek-v4-flash")
    dashscope_api_key: str = Field(alias="DASHSCOPE_API_KEY", default="")
    dashscope_base_url: str = Field(alias="DASHSCOPE_BASE_URL", default="")
    base_url: str = Field(alias="LLM_BASE_URL", default="")
    """OpenAI 兼容接口地址。留空则用模型默认地址；指向阿里百炼时需同时指定 model_provider=openai。"""
    model_provider: str = Field(alias="LLM_MODEL_PROVIDER", default="")
    """模型提供方。留空则由模型名自动推断（deepseek-* -> deepseek）；指向阿里百炼需显式设为 openai。"""

    def build_chat_model(self, **kwargs):
        """按配置构建聊天模型。

        - chat_model: 模型名，如 qwen3.8-flash
        - api_key:   模型密钥
        - base_url:  OpenAI 兼容接口地址（阿里百炼/私有化部署）
        - model_provider: 提供方，留空由模型名推断
        """
        from langchain.chat_models import init_chat_model

        options = {"api_key": self.api_key}
        if self.base_url:
            options["base_url"] = self.base_url
        if self.model_provider:
            options["model_provider"] = self.model_provider
        options.update(kwargs)

        return init_chat_model(self.chat_model, **options)

class LoggingSettings(EnvSettings):
    """日志相关配置"""
    level: str = Field(alias="LOGGING_LEVEL", default="INFO") # 可选值：DEBUG、INFO、WARNING、ERROR、CRITICAL

class RAGSettings(EnvSettings):
    """RAG相关配置"""
    mineru_token: str = Field(alias="MINERU_TOKEN", default="")
    milvus_host: str = Field(alias="MILVUS_HOST", default="127.0.0.1")
    milvus_port: int = Field(alias="MILVUS_PORT", default=19530)
    collection_name: str = Field(alias="MILVUS_COLLECTION", default="insurance_collection")
    embedding_model: str = Field(alias="EMBEDDING_MODEL", default="text-embedding-v3")
    embedding_dimensions: int = Field(alias="EMBEDDING_DIMENSIONS", default=1024)

    @computed_field
    @property
    def milvus_url(self) -> str:
        return f"http://{self.milvus_host}:{self.milvus_port}"

class Settings(BaseSettings):
    """聚合所有配置。

    既支持嵌套访问（settings.app.name / settings.db.url），
    也支持扁平访问（settings.name / settings.host），兼容两种用法。
    """
    model_config = SettingsConfigDict(extra="ignore")

    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    llm: ModelSettings = Field(default_factory=ModelSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)

    # ---- 扁平别名，兼容 settings.name / settings.host 等写法 ----
    @property
    def name(self) -> str:
        return self.app.name

    @property
    def host(self) -> str:
        return self.app.host

    @property
    def port(self) -> int:
        return self.app.port

    @property
    def debug(self) -> bool:
        return self.app.debug

# 项目启动直接初始化
settings = Settings()

def get_app_settings() -> AppSettings:
    """获取应用配置"""
    return settings.app

def get_database_settings() -> DatabaseSettings:
    """获取数据库配置"""
    return settings.db

def get_model_settings() -> ModelSettings:
    """获取模型配置"""
    return settings.llm

def get_logging_settings() -> LoggingSettings:
    """获取日志配置"""
    return settings.logging

def get_rag_settings() -> RAGSettings:
    """获取RAG配置"""
    return settings.rag
