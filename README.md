# LFM 2.5 API Server

OpenAI互換APIサーバー for Liquid Foundation Model 2.5 1.2B

M4 Mac (Apple Silicon) に最適化されたローカルLLM実行環境

## Features

- OpenAI互換API (`/v1/chat/completions`)
- **2つのモデルバリアント**: `lfm-fast` / `lfm-thinking`
- ストリーミングレスポンス対応
- 会話メモリ管理
- カスタムシステムプロンプト
- Metal (GPU) アクセラレーション

## Models

| Model | Quantization | Speed | Quality | Use Case |
|-------|--------------|-------|---------|----------|
| `lfm-fast` | Q4_K_M | ~80 tok/s | Good | チャット、高速レスポンス |
| `lfm-thinking` | Q8_0 | ~60 tok/s | Better | 推論、正確性重視 |

## Quick Start

```bash
# 1. 依存関係インストール
uv sync

# 2. 両モデルをダウンロード
uv run lfm-download -q Q4_K_M  # fast
uv run lfm-download -q Q8_0    # thinking

# 3. サーバー起動
uv run lfm-server
```

サーバーは `http://localhost:8000` で起動します。

## API Usage

### Model Selection (OpenAI互換)

```bash
# lfm-fast: 高速レスポンス
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm-fast",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# lfm-thinking: 高品質推論
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm-thinking",
    "messages": [{"role": "user", "content": "Explain quantum computing"}]
  }'
```

### Streaming

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm-fast",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true
  }'
```

### With System Prompt

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lfm-thinking",
    "messages": [
      {"role": "system", "content": "You are a helpful coding assistant."},
      {"role": "user", "content": "Write a Python function to sort a list"}
    ]
  }'
```

### Conversation Memory

```bash
# 会話を継続するには X-Conversation-ID ヘッダーを使用
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Conversation-ID: my-session-1" \
  -d '{
    "model": "lfm-fast",
    "messages": [{"role": "user", "content": "My name is Alice"}]
  }'
```

## Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

# Fast model for quick responses
response = client.chat.completions.create(
    model="lfm-fast",
    messages=[{"role": "user", "content": "Hello!"}]
)

# Thinking model for complex tasks
response = client.chat.completions.create(
    model="lfm-thinking",
    messages=[
        {"role": "system", "content": "You are a math tutor."},
        {"role": "user", "content": "Explain calculus derivatives"}
    ]
)

print(response.choices[0].message.content)
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completion (model: lfm-fast / lfm-thinking) |
| `/v1/models` | GET | List available models |
| `/v1/conversations` | GET/POST | Manage conversations |
| `/v1/conversations/{id}` | GET/DELETE | Get/delete conversation |
| `/v1/conversations/{id}/clear` | POST | Clear conversation history |
| `/health` | GET | Health check |

## Configuration

環境変数または `.env` ファイルで設定:

| Variable | Default | Description |
|----------|---------|-------------|
| `LFM_HOST` | `0.0.0.0` | Server host |
| `LFM_PORT` | `8000` | Server port |
| `LFM_DEFAULT_MODEL` | `fast` | Default model (fast/thinking) |
| `LFM_N_CTX` | `4096` | Context window |
| `LFM_N_GPU_LAYERS` | `-1` | GPU layers (-1 = all) |

## Docker

```bash
# 起動
./scripts/docker-run.sh

# または
docker compose up --build -d

# 停止
docker compose down
```

**Note**: Dockerコンテナ内ではMetal GPUアクセラレーション不可。M4 Macで最高速度を得るにはローカル実行を推奨。

## License

Model: [Liquid AI LFM License](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF)
Code: MIT
