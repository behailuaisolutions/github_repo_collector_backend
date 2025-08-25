import logging
import json
import re
from typing import Dict, Any, Optional

from llama_index.core import VectorStoreIndex, PromptTemplate

import config
from llm_interface import get_llm

# Configure a logger for this module
logger = logging.getLogger(__name__)

def clean_json_response(raw_response: str) -> Optional[Dict[str, Any]]:
    """
    Cleans and parses the LLM's raw string response to extract a valid JSON object.

    Handles cases where the LLM might wrap the JSON in markdown code blocks
    or add extraneous text.

    Args:
        raw_response: The raw string output from the language model.

    Returns:
        A dictionary parsed from the JSON, or None if parsing fails.
    """
    # Use a regex to find the JSON block, even with surrounding text/markdown
    json_match = re.search(r"\{.*\}", raw_response, re.DOTALL)
    
    if not json_match:
        logger.error("AI response did not contain a valid JSON object.")
        return None
        
    json_str = json_match.group(0)
    
    try:
        # The primary goal is to parse the extracted JSON string
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode JSON from AI response: {e}")
        logger.debug(f"Raw response was:\n{raw_response}")
        return None

def analyze_repository_with_rag(index: VectorStoreIndex) -> Optional[Dict[str, Any]]:
    """
    Analyzes a repository using its vector index to generate a structured summary.

    This function queries the index using a predefined RAG pipeline to produce
    the 'superpower' analysis based on the README content.

    Args:
        index: The VectorStoreIndex for the repository.

    Returns:
        A dictionary containing the structured analysis, or None if it fails.
    """
    logger.info("Performing RAG-based analysis to generate structured summary...")
    try:
        llm = get_llm()
        
        # Create a LlamaIndex PromptTemplate from the string in our config file
        analysis_prompt = PromptTemplate(template=config.AI_ANALYSIS_PROMPT_TEMPLATE)
        
        # Create a query engine from the index.
        # This engine combines the retriever, our custom prompt, and the LLM.
        query_engine = index.as_query_engine(
            llm=llm,
            text_qa_template=analysis_prompt,
            similarity_top_k=config.SIMILARITY_TOP_K
        )
        
        # The query here is simple because the detailed instructions are in the prompt template.
        # The query's main purpose is to trigger the retrieval of relevant context.
        query = "Generate the structured JSON analysis for this repository."
        
        response = query_engine.query(query)
        raw_text_response = response.response
        
        # Clean and parse the potentially messy LLM output
        structured_analysis = clean_json_response(raw_text_response)
        
        if structured_analysis:
            logger.info("Successfully generated and parsed structured analysis.")
            return structured_analysis
        else:
            logger.error("Failed to get a valid structured analysis from the AI.")
            return None

    except Exception as e:
        logger.error(f"An unexpected error occurred during repository analysis: {e}")
        return None