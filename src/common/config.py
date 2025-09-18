from __future__ import annotations
import os
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv

def load_env()->None:
    root = Path(".")
    flag = False
    for name in (".env_arm64",".env_x86_64",".env"):
        fp = root/name
        if(fp.exists()):
            load_dotenv(fp)
            flag = True
            break
    if(not flag):
        raise EnvironmentFileNotFoundError("Env file not found. Please add a .env file in the root directory.")

class AppConfig(BaseModel):
    # 关闭以 model_ 开头的保留前缀保护，避免 model_name 警告
    model_config = {"protected_namespaces": ()}

    openai_base_url:str = Field(default="http://localhost:11434/v1")
    openai_api_key:str = Field(default="ollama")
    model_name:str = Field(default="qwen3:14b")

    timeout_connect:float = Field(default=10.0,gt=0)
    timeout_read:float = Field(default=60.0,gt=0)
    max_retries:int = Field(default=2,ge=0)
    backoff_factor:float = Field(default=0.3,ge=0.0)

    memory_max_messages:int = Field(default=12,ge=1)
    memory_max_chars:int = Field(default=6000,ge=500)

    log_level:str = Field(default="INFO")

    @staticmethod
    def from_env()->"AppConfig":
        load_env()
        return AppConfig(
            openai_base_url=os.getenv("OPENAI_BASE_URL","http://localhost:11434/v1"),
            openai_api_key=os.getenv("OPENAI_API_KEY","ollama"),
            model_name=os.getenv("MODEL_NAME","qwen3:14b"),
            timeout_connect=float(os.getenv("TIMEOUT_CONNECT","10")),
            timeout_read=float(os.getenv("TIMEOUT_READ","60")),
            max_retries=int(os.getenv("MAX_RETRIES","2")),
            backoff_factor=float(os.getenv("BACKOFF_FACTOR","0.3")),
            memory_max_messages=int(os.getenv("MEMORY_MAX_MESSAGES","12")),
            memory_max_chars=int(os.getenv("MEMORY_MAX_CHARS","6000")),
            log_level=os.getenv("LOG_LEVEL","INFO"),
        )