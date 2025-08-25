import logging
import sys
import json
from typing import List, Dict, Any

def setup_logging():
    """
    Configures a basic but clean logging format for the entire application.
    This ensures that logs from all modules are consistent.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

def read_repo_urls(filepath: str) -> List[str]:
    """
    Reads a list of GitHub repository URLs from a text file.

    Args:
        filepath: The path to the text file (e.g., "repos.txt").

    Returns:
        A list of URLs, with whitespace and empty lines removed.
    """
    logger = logging.getLogger(__name__)
    try:
        with open(filepath, 'r') as file:
            urls = [line.strip() for line in file if line.strip()]
        logger.info(f"Read {len(urls)} repository URLs from '{filepath}'.")
        return urls
    except FileNotFoundError:
        logger.error(f"Input file not found: '{filepath}'. Please create it.")
        return []

def save_to_json(data: List[Dict[str, Any]], filepath: str):
    """
    Saves a list of dictionaries to a JSON file with pretty printing.

    This function writes the entire dataset at once, which is more efficient
    than reading and writing for every single repository.

    Args:
        data: The list of repository data to save.
        filepath: The path to the output JSON file.
    """
    logger = logging.getLogger(__name__)
    try:
        with open(filepath, 'w') as file:
            json.dump(data, file, indent=4)
        logger.info(f"Successfully saved data to '{filepath}'.")
    except Exception as e:
        logger.error(f"Failed to save data to JSON file '{filepath}': {e}")