import os

# --- Path and File Configuration ---

# The input file containing a list of GitHub repository URLs, one per line.
# This makes it easy to change the list of repos without touching the code.
URL_LIST_FILE = "repos.txt"

# The final output file where the structured analysis of all repos will be saved.
OUTPUT_JSON_FILE = "superpower_repos.json"

# The directory where persistent vector indexes for each repo will be stored.
# This is crucial for making the chat feature instant on subsequent runs.
INDEX_SAVE_DIR = "storage/indexes"


# --- LLM and Embedding Model Configuration ---

# The Ollama model ID used for generating the analysis and answering questions.
# Make sure you have pulled this model with `ollama pull <model_name>`
LLM_MODEL_ID = "mistral"

# The Hugging Face model used for creating vector embeddings from the repo content.
EMBEDDING_MODEL_ID = "BAAI/bge-small-en-v1.5"

# The base URL for the Ollama server.
OLLAMA_BASE_URL = "http://localhost:11434"

# Request timeout for the LLM. Local models can sometimes be slow to respond.
LLM_REQUEST_TIMEOUT = 120.0


# --- RAG (Retrieval-Augmented Generation) Configuration ---

# Defines the size of text chunks (in tokens) when processing the README.
CHUNK_SIZE = 512

# The number of top similar chunks to retrieve from the vector store to answer a query.
SIMILARITY_TOP_K = 3


# --- AI Analysis Prompt Template ---

# This is the heart of the integration. This prompt guides the LLM to perform
# the "Collector's" analysis using the "Icebreaker's" deep knowledge from the README.
# It explicitly asks for a JSON object, making the output reliable.
AI_ANALYSIS_PROMPT_TEMPLATE = """
Context information from the GitHub repository's README is below.
---------------------
{context_str}
---------------------
Given the information about the GitHub repository, your task is to analyze it as an expert AI engineer and educator.
Provide a structured JSON response with exactly the following fields:

- "superpower_category": (Choose ONE from: 'LLM Development', 'AI Agents', 'ML Engineering', 'Prompt Engineering', 'Generative AI', 'ML Systems Design', 'Education & Courses')
- "reason_for_superpower": (A concise one-sentence explanation for why this repository is powerful for AI engineers, based on the context.)
- "difficulty_level": (Choose ONE: 'Beginner', 'Intermediate', 'Advanced')
- "key_takeaway": (In one sentence, what is the single most important concept, skill, or tool someone will learn from this resource?)
- "best_for": (Describe the ideal developer or learner who would benefit most from this repository.)

Your response MUST be ONLY a valid JSON object. Do not include any other text, greetings, or explanations.
"""