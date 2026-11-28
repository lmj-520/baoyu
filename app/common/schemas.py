from datetime import datetime

from pydantic import BaseModel, field_serializer


class DateTimeLocalMixin(BaseModel):
    """把 datetime 字段序列化为本地时区的可读字符串。

    默认 Pydantic 会输出 ISO8601 的 UTC 时间（如 2026-11-16T10:38:29.009910Z），
    跟服务器本地时间差一个时区offset，看着不直观。
    这里统一转成本地时区并只保留到秒。
    """

    @field_serializer("created_at", "updated_at", check_fields=False)
    def serialize_datetime(self, value: datetime) -> str:
        if value is None:
            return ""
        if value.tzinfo is not None:
            value = value.astimezone()
        return value.strftime("%Y-%m-%d %H:%M:%S")
