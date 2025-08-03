import os
import time
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, Request, Header
from fastapi.responses import StreamingResponse
from fastapi.middleware.base import BaseHTTPMiddleware
from pydantic import BaseModel
from langchain_openai import OpenAI, ChatOpenAI
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import LLMChain
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import json
import logging

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Text-AI Microservice",
    description="A REST API microservice providing text processing capabilities using OpenAI's language models",
    version="1.0.0"
)

# Pydantic Models
class SummarizeRequest(BaseModel):
    text: str
    max_tokens: Optional[int] = None

class SummarizeResponse(BaseModel):
    summary: str

class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    sentiment: str

class ParaphraseRequest(BaseModel):
    text: str

class ParaphraseResponse(BaseModel):
    paraphrase: str

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]

class ChatResponse(BaseModel):
    reply: str

# Logging Middleware
class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        timestamp = datetime.now().isoformat()
        
        response = await call_next(request)
        
        duration = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        logger.info(
            f"[{timestamp}] {request.method} {request.url.path} - "
            f"Status: {response.status_code} - Duration: {duration:.2f}ms"
        )
        
        return response

# Add logging middleware
app.add_middleware(LoggingMiddleware)

# Dependencies
def get_openai_client() -> ChatOpenAI:
    """Dependency that returns a configured ChatOpenAI client"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")
    
    return ChatOpenAI(
        api_key=api_key,
        model="gpt-3.5-turbo",
        temperature=0.7
    )

def get_legacy_openai_client() -> OpenAI:
    """Dependency that returns a configured OpenAI client for legacy LLMChain"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")
    
    return OpenAI(
        api_key=api_key,
        model="gpt-3.5-turbo-instruct",
        temperature=0.7
    )

def verify_api_key(x_api_key: str = Header(...)) -> str:
    """Dependency that verifies the X-API-KEY header"""
    expected_key = os.getenv("API_KEY")
    if not expected_key:
        raise HTTPException(status_code=500, detail="API key not configured")
    
    if x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return x_api_key

# Endpoints
@app.post("/summarize", response_model=SummarizeResponse)
async def summarize_text(
    request: SummarizeRequest,
    llm: OpenAI = Depends(get_legacy_openai_client),
    api_key: str = Depends(verify_api_key)
):
    """Summarize the provided text in one paragraph"""
    if len(request.text) < 50:
        raise HTTPException(status_code=400, detail="Text too short")
    
    prompt_template = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text in one paragraph:\n\n{text}"
    )
    
    chain = LLMChain(llm=llm, prompt=prompt_template)
    
    # Apply max_tokens if provided
    if request.max_tokens:
        llm.max_tokens = request.max_tokens
    
    summary = await chain.arun(text=request.text)
    
    return SummarizeResponse(summary=summary.strip())

@app.post("/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(
    request: SentimentRequest,
    llm: OpenAI = Depends(get_legacy_openai_client),
    api_key: str = Depends(verify_api_key)
):
    """Classify the sentiment of the provided text"""
    prompt_template = PromptTemplate(
        input_variables=["text"],
        template="Classify the sentiment of this text as Positive, Negative, or Neutral:\n\n{text}"
    )
    
    chain = LLMChain(llm=llm, prompt=prompt_template)
    sentiment = await chain.arun(text=request.text)
    
    # Clean up the response to ensure it's one of the expected values
    sentiment_clean = sentiment.strip().title()
    if sentiment_clean not in ["Positive", "Negative", "Neutral"]:
        # Fallback to Neutral if the response is not as expected
        sentiment_clean = "Neutral"
    
    return SentimentResponse(sentiment=sentiment_clean)

@app.post("/paraphrase", response_model=ParaphraseResponse)
async def paraphrase_text(
    request: ParaphraseRequest,
    llm: OpenAI = Depends(get_legacy_openai_client),
    api_key: str = Depends(verify_api_key)
):
    """Paraphrase the provided text while preserving its meaning"""
    prompt_template = PromptTemplate(
        input_variables=["text"],
        template="Paraphrase the following text while preserving its meaning:\n\n{text}"
    )
    
    chain = LLMChain(llm=llm, prompt=prompt_template)
    paraphrase = await chain.arun(text=request.text)
    
    return ParaphraseResponse(paraphrase=paraphrase.strip())

@app.post("/chat", response_model=ChatResponse)
async def chat_completion(
    request: ChatRequest,
    chat_model: ChatOpenAI = Depends(get_openai_client),
    api_key: str = Depends(verify_api_key)
):
    """Generate a chat completion based on the provided messages"""
    # Convert Pydantic models to LangChain message format
    messages = []
    for msg in request.messages:
        if msg.role == "system":
            messages.append(SystemMessage(content=msg.content))
        elif msg.role == "user":
            messages.append(HumanMessage(content=msg.content))
    
    # Create a chat prompt template
    chat_prompt = ChatPromptTemplate.from_messages(messages)
    
    # Generate response
    response = await chat_model.ainvoke(messages)
    reply = response.content
    
    return ChatResponse(reply=reply.strip())

@app.get("/chat-stream")
async def chat_stream(
    message: str,
    chat_model: ChatOpenAI = Depends(get_openai_client),
    api_key: str = Depends(verify_api_key)
):
    """Stream chat completion responses as Server-Sent Events"""
    
    async def generate_stream():
        # Configure the model for streaming
        streaming_model = ChatOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-3.5-turbo",
            temperature=0.7,
            streaming=True
        )
        
        # Create messages
        messages = [HumanMessage(content=message)]
        
        # Stream the response
        full_response = ""
        try:
            async for chunk in streaming_model.astream(messages):
                if hasattr(chunk, 'content') and chunk.content:
                    token = chunk.content
                    full_response += token
                    # Send each token as SSE
                    yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception:
            # Fallback to non-streaming if streaming fails
            response = await streaming_model.ainvoke(messages)
            full_response = response.content
            # Send the full response as tokens
            for token in full_response.split():
                yield f"data: {json.dumps({'token': token + ' '})}\n\n"
        
        # Send final response
        yield f"data: {json.dumps({'reply': full_response})}\n\n"
        yield "data: [DONE]\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )

@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "Text-AI Microservice",
        "version": "1.0.0",
        "endpoints": ["/summarize", "/sentiment", "/paraphrase", "/chat", "/chat-stream"],
        "docs": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)