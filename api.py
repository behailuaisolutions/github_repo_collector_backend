import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

import asyncio
from typing import AsyncGenerator

# Import our custom modules
import config
from llm_interface import get_llm, get_embedding_model
from rag_processor import get_index_path
from utils import setup_logging
from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
import os

# --- Basic Setup ---
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Project Intelligence Hub API",
    description="API for querying pre-processed GitHub repositories.",
    version="1.0.0"
)

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class ChatRequest(BaseModel):
    repo_name: str
    message: str

# --- In-memory cache ---
query_engine_cache = {}

# --- Helper Functions ---
def get_available_repos() -> list:
    if not os.path.exists(config.INDEX_SAVE_DIR):
        return []
    repo_dirs = os.listdir(config.INDEX_SAVE_DIR)
    return [name.replace("_", "/", 1) for name in repo_dirs]

def load_query_engine(repo_name: str):
    if repo_name in query_engine_cache:
        return query_engine_cache[repo_name]

    index_path = get_index_path(repo_name)
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail=f"Index for '{repo_name}' not found.")
    
    logger.info(f"Loading index for '{repo_name}' into API cache...")
    storage_context = StorageContext.from_defaults(persist_dir=index_path)
    embedding_model = get_embedding_model()
    index = load_index_from_storage(storage_context, embed_model=embedding_model)
    
    llm = get_llm()
    query_engine = index.as_query_engine(llm=llm, similarity_top_k=config.SIMILARITY_TOP_K, streaming=True)
    
    query_engine_cache[repo_name] = query_engine
    logger.info(f"Index for '{repo_name}' loaded and cached.")
    return query_engine

# --- THIS IS THE MISSING FUNCTION THAT WE ARE ADDING NOW ---
async def stream_chat_response(repo_name: str, message: str) -> AsyncGenerator[str, None]:
    """An async generator that streams the LLM response token by token."""
    try:
        query_engine = load_query_engine(repo_name)
        response = query_engine.query(message)
        
        for token in response.response_gen:
            yield token
            await asyncio.sleep(0)
    except Exception as e:
        logger.error(f"Error during chat streaming for repo '{repo_name}': {e}")
        yield f"Error: Could not process request for {repo_name}."

# --- API Endpoints ---
@app.get("/api/repositories", tags=["Repositories"])
async def list_repositories():
    """Returns a list of all available, pre-processed repositories."""
    logger.info("Request received for /api/repositories")
    repos = get_available_repos()
    logger.info(f"Found {len(repos)} repositories to return.")
    return {"repositories": repos}

@app.post("/api/chat", tags=["Chat"])
async def chat(request: ChatRequest):
    """Handles a chat request and streams the response back token-by-token."""
    return EventSourceResponse(stream_chat_response(request.repo_name, request.message))