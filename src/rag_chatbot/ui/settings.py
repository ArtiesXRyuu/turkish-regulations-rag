"""Strict operational configuration for the synthetic local UI."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class UISettings:
    version: str = "ui-v1"
    bind: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    analytics: bool = False
    waiting_requests: int = 2
    concurrency: int = 1
    question_chars: int = 600
    request_bytes: int = 8192
    request_read_seconds: int = 5
    uploads: bool = False
    serve_user_files: bool = False
    log_content: bool = False
    persist_history: bool = False
    shutdown_seconds: int = 40

    def __post_init__(self):
        for name in ("version", "bind", "share", "analytics", "waiting_requests", "concurrency",
                     "uploads", "serve_user_files", "log_content", "persist_history"):
            expected = self.__dataclass_fields__[name].default
            value = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError("Unsupported local hosting policy")
        for value, minimum, maximum in (
            (self.port, 1024, 65535), (self.question_chars, 1, 600), (self.request_bytes, 4096, 8192),
            (self.request_read_seconds, 1, 5), (self.shutdown_seconds, 36, 45),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("Operational limit out of bounds")
