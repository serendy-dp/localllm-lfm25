import asyncio
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from lfm25_api import __version__
from lfm25_api.config import settings, MODEL_VARIANTS
from lfm25_api.llm import generate, generate_stream
from lfm25_api.memory import memory
from lfm25_api.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ConversationCreate,
    ConversationResponse,
    ModelInfo,
    ModelsResponse,
    Usage,
)

MODEL_MAPPING = {
    "lfm-fast": "fast",
    "lfm-thinking": "thinking",
    "lfm2.5-fast": "fast",
    "lfm2.5-thinking": "thinking",
    "fast": "fast",
    "thinking": "thinking",
}


def get_variant_from_model(model: str) -> str:
    return MODEL_MAPPING.get(model, settings.default_model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"LFM 2.5 API Server v{__version__}")
    print(f"Models: fast (Q4_K_M), thinking (Q8_0)")
    print(f"Default: {settings.default_model}")
    print(f"Context: {settings.n_ctx} tokens")
    yield
    print("Shutting down...")


app = FastAPI(
    title="LFM 2.5 API",
    description="OpenAI-compatible API for LFM 2.5 1.2B with fast/thinking variants",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models():
    return ModelsResponse(
        data=[
            ModelInfo(id="lfm-fast"),
            ModelInfo(id="lfm-thinking"),
        ]
    )


@app.get("/v1/models/{model_id}", response_model=ModelInfo)
async def get_model(model_id: str):
    if model_id not in MODEL_MAPPING:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found. Available: lfm-fast, lfm-thinking",
        )
    return ModelInfo(id=model_id)


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    x_conversation_id: str | None = Header(default=None, alias="X-Conversation-ID"),
):
    variant = get_variant_from_model(request.model)
    conversation = memory.get_or_create(x_conversation_id)

    for msg in request.messages:
        if msg.role != "system":
            conversation.add_message(msg)

    system_prompt = None
    for msg in request.messages:
        if msg.role == "system":
            system_prompt = msg.content
            break

    if system_prompt:
        conversation.system_prompt = system_prompt

    messages = conversation.get_messages_for_inference()

    if request.stream:
        return await _stream_response(request, messages, conversation.id, variant)

    response_text, prompt_tokens, completion_tokens = generate(
        messages=messages,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        variant=variant,
    )

    assistant_msg = ChatMessage(role="assistant", content=response_text)
    conversation.add_message(assistant_msg)

    return ChatCompletionResponse(
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=assistant_msg,
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


async def _stream_response(
    request: ChatCompletionRequest,
    messages: list[ChatMessage],
    conversation_id: str,
    variant: str,
):
    async def event_generator():
        full_response = []
        chunk_id = f"chatcmpl-{conversation_id[:8]}"

        stream_gen = generate_stream(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop=request.stop,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            variant=variant,
        )

        for token in stream_gen:
            full_response.append(token)
            chunk = ChatCompletionChunk(
                id=chunk_id,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta={"content": token},
                        finish_reason=None,
                    )
                ],
            )
            yield {"event": "message", "data": chunk.model_dump_json()}
            await asyncio.sleep(0)

        final_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta={},
                    finish_reason="stop",
                )
            ],
        )
        yield {"event": "message", "data": final_chunk.model_dump_json()}
        yield {"event": "message", "data": "[DONE]"}

        conversation = memory.get(conversation_id)
        if conversation:
            assistant_msg = ChatMessage(role="assistant", content="".join(full_response))
            conversation.add_message(assistant_msg)

    return EventSourceResponse(event_generator(), media_type="text/event-stream")


@app.post("/v1/conversations", response_model=ConversationResponse)
async def create_conversation(request: ConversationCreate | None = None):
    system_prompt = request.system_prompt if request else None
    conversation = memory.create(system_prompt)
    return ConversationResponse(
        id=conversation.id,
        system_prompt=conversation.system_prompt,
        message_count=len(conversation.messages),
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


@app.get("/v1/conversations", response_model=list[ConversationResponse])
async def list_conversations():
    return [
        ConversationResponse(
            id=conv.id,
            system_prompt=conv.system_prompt,
            message_count=len(conv.messages),
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )
        for conv in memory.list_all()
    ]


@app.get("/v1/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(conversation_id: str):
    conversation = memory.get(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return ConversationResponse(
        id=conversation.id,
        system_prompt=conversation.system_prompt,
        message_count=len(conversation.messages),
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


@app.delete("/v1/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if not memory.delete(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "deleted", "id": conversation_id}


@app.post("/v1/conversations/{conversation_id}/clear")
async def clear_conversation(conversation_id: str):
    conversation = memory.get(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation.clear()
    return {"status": "cleared", "id": conversation_id}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": __version__, "default_model": settings.default_model}


def run():
    uvicorn.run(
        "lfm25_api.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
