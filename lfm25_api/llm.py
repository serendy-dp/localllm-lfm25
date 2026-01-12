from collections.abc import Iterator
from pathlib import Path

from llama_cpp import Llama

from lfm25_api.config import settings
from lfm25_api.schemas import ChatMessage

_models: dict[str, Llama] = {}


def get_llm(variant: str | None = None) -> Llama:
    variant = variant or settings.default_model

    if variant not in _models:
        model_path = settings.get_model_path(variant)
        if not model_path.is_absolute():
            model_path = Path.cwd() / model_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                f"Run 'uv run lfm-download -q Q4_K_M' or 'uv run lfm-download -q Q8_0' to download."
            )

        _models[variant] = Llama(
            model_path=str(model_path),
            n_ctx=settings.n_ctx,
            n_threads=settings.n_threads,
            n_gpu_layers=settings.n_gpu_layers,
            n_batch=settings.n_batch,
            verbose=False,
        )
    return _models[variant]


def format_messages_for_llm(messages: list[ChatMessage]) -> str:
    formatted = []
    for msg in messages:
        if msg.role == "system":
            formatted.append(f"<|system|>\n{msg.content}<|end|>")
        elif msg.role == "user":
            formatted.append(f"<|user|>\n{msg.content}<|end|>")
        elif msg.role == "assistant":
            formatted.append(f"<|assistant|>\n{msg.content}<|end|>")
    formatted.append("<|assistant|>\n")
    return "\n".join(formatted)


def generate(
    messages: list[ChatMessage],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    stop: str | list[str] | None = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    variant: str | None = None,
) -> tuple[str, int, int]:
    llm = get_llm(variant)
    llm.reset()
    prompt = format_messages_for_llm(messages)

    stop_sequences = ["<|end|>", "<|user|>", "<|system|>"]
    if stop:
        if isinstance(stop, str):
            stop_sequences.append(stop)
        else:
            stop_sequences.extend(stop)

    output = llm(
        prompt,
        max_tokens=max_tokens or settings.default_max_tokens,
        temperature=temperature or settings.default_temperature,
        top_p=top_p or settings.default_top_p,
        stop=stop_sequences,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
    )

    response_text = output["choices"][0]["text"].strip()
    prompt_tokens = output["usage"]["prompt_tokens"]
    completion_tokens = output["usage"]["completion_tokens"]

    return response_text, prompt_tokens, completion_tokens


def generate_stream(
    messages: list[ChatMessage],
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    stop: str | list[str] | None = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    variant: str | None = None,
) -> Iterator[str]:
    llm = get_llm(variant)
    llm.reset()
    prompt = format_messages_for_llm(messages)

    stop_sequences = ["<|end|>", "<|user|>", "<|system|>"]
    if stop:
        if isinstance(stop, str):
            stop_sequences.append(stop)
        else:
            stop_sequences.extend(stop)

    stream = llm(
        prompt,
        max_tokens=max_tokens or settings.default_max_tokens,
        temperature=temperature or settings.default_temperature,
        top_p=top_p or settings.default_top_p,
        stop=stop_sequences,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        stream=True,
    )

    for chunk in stream:
        token = chunk["choices"][0]["text"]
        if token:
            yield token
