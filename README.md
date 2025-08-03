# Text-AI Microservice with FastAPI & LangChain

A REST API microservice that provides text processing capabilities using OpenAI's language models through LangChain integration.

## Features

- **Summarization**: Summarize long text into concise paragraphs
- **Sentiment Analysis**: Classify text sentiment as Positive, Negative, or Neutral
- **Paraphrasing**: Rephrase text while preserving meaning
- **Chat Completion**: Interactive chat with AI assistant
- **Streaming Chat**: Real-time streaming chat responses (bonus feature)

## API Endpoints

- `POST /summarize` - Summarize text
- `POST /sentiment` - Analyze sentiment
- `POST /paraphrase` - Paraphrase text
- `POST /chat` - Chat completion
- `GET /chat-stream` - Streaming chat (bonus)

## Security

All endpoints are secured with API key authentication via `X-API-KEY` header.

## Setup Instructions

### Prerequisites

- Python 3.11.8
- OpenAI API key

### Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment variables:
   ```bash
   cp env_example.txt .env
   ```
   Edit `.env` file and add your API keys:
   - `OPENAI_API_KEY`: Your OpenAI API key
   - `API_KEY`: Your custom API key for endpoint authentication

### Running the Service

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The service will be available at:
- API: http://localhost:8000
- Swagger Documentation: http://localhost:8000/docs
- ReDoc Documentation: http://localhost:8000/redoc

### Testing the API

A comprehensive test script is provided to verify all endpoints:

```bash
python test_api.py
```

This script tests all endpoints including authentication, validation errors, and streaming responses.

## API Usage

### Authentication

Include the `X-API-KEY` header in all requests:

```bash
curl -X POST "http://localhost:8000/summarize" \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text to summarize here..."}'
```

### Example Requests

#### Summarize Text
```bash
curl -X POST "http://localhost:8000/summarize" \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"text": "Long text to summarize...", "max_tokens": 100}'
```

#### Analyze Sentiment
```bash
curl -X POST "http://localhost:8000/sentiment" \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'
```

#### Paraphrase Text
```bash
curl -X POST "http://localhost:8000/paraphrase" \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"text": "The quick brown fox jumps over the lazy dog."}'
```

#### Chat Completion
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "X-API-KEY: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello, how are you?"}]}'
```

#### Streaming Chat
```bash
curl -X GET "http://localhost:8000/chat-stream?message=Tell me a story" \
  -H "X-API-KEY: your-api-key"
```

## Development

The service includes comprehensive logging middleware that tracks:
- Request timestamp
- Request path and HTTP method
- Response status code
- Request duration in milliseconds

## Technology Stack

- **FastAPI**: Modern, fast web framework for building APIs
- **LangChain**: Framework for developing applications with language models
- **OpenAI**: Large language model provider
- **Uvicorn**: ASGI server for running the application
- **Pydantic**: Data validation using Python type annotations