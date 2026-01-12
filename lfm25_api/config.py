from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_VARIANTS = {
    "fast": {
        "filename": "LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
        "quantization": "Q4_K_M",
    },
    "thinking": {
        "filename": "LFM2.5-1.2B-Instruct-Q8_0.gguf",
        "quantization": "Q8_0",
    },
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LFM_",
        extra="ignore",
    )

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    models_dir: Path = Field(default=Path("models"))
    model_repo: str = Field(default="LiquidAI/LFM2.5-1.2B-Instruct-GGUF")
    default_model: Literal["fast", "thinking"] = Field(default="fast")

    n_ctx: int = Field(default=4096)
    n_threads: int = Field(default=8)
    n_gpu_layers: int = Field(default=-1)
    n_batch: int = Field(default=512)

    default_max_tokens: int = Field(default=2048)
    default_temperature: float = Field(default=0.7)
    default_top_p: float = Field(default=0.9)

    max_conversations: int = Field(default=100)
    max_messages_per_conversation: int = Field(default=50)

    default_system_prompt: str = Field(
        default="You are a helpful, harmless, and honest AI assistant.",
    )

    def get_model_path(self, variant: str | None = None) -> Path:
        variant = variant or self.default_model
        if variant not in MODEL_VARIANTS:
            variant = self.default_model
        filename = MODEL_VARIANTS[variant]["filename"]
        return self.models_dir / filename


settings = Settings()
