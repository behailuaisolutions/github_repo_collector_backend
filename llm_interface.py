import logging
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import config  # Import our central configuration file

# Configure a logger for this module
logger = logging.getLogger(__name__)

def get_llm() -> Ollama:
    """
    Creates and returns the primary LLM instance using Ollama.

    The configuration (model ID, URL, timeout) is pulled directly from the config.py file,
    ensuring a single source of truth for model setup.

    Returns:
        An Ollama LLM instance ready for use.
    """
    try:
        llm = Ollama(
            model=config.LLM_MODEL_ID,
            base_url=config.OLLAMA_BASE_URL,
            request_timeout=config.LLM_REQUEST_TIMEOUT
        )
        logger.info(f"Successfully created Ollama LLM instance for model: '{config.LLM_MODEL_ID}'")
        return llm
    except Exception as e:
        logger.error(f"Failed to create Ollama LLM instance: {e}")
        raise

def get_embedding_model() -> HuggingFaceEmbedding:
    """
    Creates and returns the embedding model instance from Hugging Face.

    The model ID is pulled from the config.py file. This model is responsible
    for converting text (from READMEs) into numerical vectors for similarity search.

    Returns:
        A HuggingFaceEmbedding model instance ready for use.
    """
    try:
        # LlamaIndex will automatically download this model on the first run.
        # It will be cached locally for subsequent uses.
        embedding_model = HuggingFaceEmbedding(model_name=config.EMBEDDING_MODEL_ID)
        logger.info(f"Successfully created HuggingFace Embedding model: '{config.EMBEDDING_MODEL_ID}'")
        return embedding_model
    except Exception as e:
        logger.error(f"Failed to create HuggingFace Embedding model: {e}")
        raise