import logging
import os
from typing import Dict, Any, Optional

from llama_index.core import Document, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter

import config
from llm_interface import get_embedding_model

# Configure a logger for this module
logger = logging.getLogger(__name__)

def get_index_path(repo_full_name: str) -> str:
    """
    Generates a unique, safe directory path for storing a repo's index.
    Example: "dair-ai/Prompt-Engineering-Guide" -> "storage/indexes/dair-ai_Prompt-Engineering-Guide"
    """
    safe_name = repo_full_name.replace("/", "_")
    return os.path.join(config.INDEX_SAVE_DIR, safe_name)

def create_and_save_index(repo_data: Dict[str, Any]) -> Optional[VectorStoreIndex]:
    """
    Creates a vector index from repository data and saves it to disk.

    This function processes the README and key metadata, chunks it, embeds it
    using the configured embedding model, and persists the resulting index
    to a unique directory for that repository.

    Args:
        repo_data: The dictionary of data fetched by the github_client.

    Returns:
        The created VectorStoreIndex object, or None if an error occurred.
    """
    repo_full_name = repo_data.get("full_name")
    if not repo_full_name:
        logger.error("Cannot create index: 'full_name' is missing from repo_data.")
        return None

    index_path = get_index_path(repo_full_name)
    
    # --- Create the content to be indexed ---
    # We combine the most important metadata with the full README for rich context.
    content_to_index = (
        f"Repository Name: {repo_data.get('name', 'N/A')}\n"
        f"Owner: {repo_data.get('owner', 'N/A')}\n"
        f"Description: {repo_data.get('description', 'N/A')}\n"
        f"Primary Language: {repo_data.get('language', 'N/A')}\n\n"
        f"--- README Content ---\n"
        f"{repo_data.get('readme_content', '')}"
    )

    try:
        logger.info(f"Creating new index for {repo_full_name}...")
        document = Document(text=content_to_index)
        
        # --- Chunk the document ---
        splitter = SentenceSplitter(chunk_size=config.CHUNK_SIZE)
        nodes = splitter.get_nodes_from_documents([document])
        
        # --- Create and persist the index ---
        embedding_model = get_embedding_model()
        index = VectorStoreIndex(nodes, embed_model=embedding_model, show_progress=False)
        
        # The persist method saves the index to the specified directory.
        index.storage_context.persist(persist_dir=index_path)
        
        logger.info(f"Successfully created and saved index to: {index_path}")
        return index

    except Exception as e:
        logger.error(f"Failed to create or save index for {repo_full_name}: {e}")
        return None

def load_or_create_index(repo_data: Dict[str, Any]) -> Optional[VectorStoreIndex]:
    """
    Loads a vector index from disk if it exists, otherwise creates a new one.

    This is the main entry point for getting an index. It prevents reprocessing
    repositories that have already been indexed, making the system efficient.

    Args:
        repo_data: The dictionary of data fetched by the github_client.

    Returns:
        The loaded or newly created VectorStoreIndex object, or None on failure.
    """
    repo_full_name = repo_data.get("full_name")
    if not repo_full_name:
        logger.error("Cannot load or create index: 'full_name' is missing.")
        return None

    index_path = get_index_path(repo_full_name)

    if os.path.exists(index_path):
        try:
            logger.info(f"Loading existing index for {repo_full_name} from {index_path}...")
            storage_context = StorageContext.from_defaults(persist_dir=index_path)
            embedding_model = get_embedding_model() # Must provide the same model used for creation
            index = load_index_from_storage(storage_context, embed_model=embedding_model)
            logger.info("Index loaded successfully.")
            return index
        except Exception as e:
            logger.warning(f"Failed to load existing index for {repo_full_name}: {e}. Will attempt to recreate it.")
            # Fall through to create a new one if loading fails
    
    # If index does not exist or loading failed, create it.
    return create_and_save_index(repo_data)