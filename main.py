import logging
import time
from typing import List, Dict, Any

# Import our custom modules
import config
from github_client import get_repo_name_from_url, fetch_github_repo_data
from rag_processor import load_or_create_index
from analysis_engine import analyze_repository_with_rag
from utils import setup_logging, read_repo_urls, save_to_json

# Setup application-wide logging
setup_logging()
logger = logging.getLogger(__name__)

def process_repository(url: str) -> Dict[str, Any]:
    """
    Executes the full processing pipeline for a single GitHub repository URL.

    This involves:
    1. Fetching repository data via the GitHub API.
    2. Creating or loading its persistent vector index.
    3. Generating a structured analysis using the RAG pipeline.
    4. Combining all data into a final result object.

    Args:
        url: The full URL of the GitHub repository.

    Returns:
        A dictionary containing the combined data and analysis.
    """
    logger.info(f"--- Starting processing for: {url} ---")
    
    repo_name = get_repo_name_from_url(url)
    if not repo_name:
        return {"url": url, "error": "Could not parse repository name from URL."}

    # --- Step 1: Fetch Data from GitHub ---
    repo_data = fetch_github_repo_data(repo_name)
    if not repo_data:
        return {"url": url, "error": f"Failed to fetch data for {repo_name}."}
    
    logger.info(f"Successfully fetched data for '{repo_data['full_name']}'.")

    # --- Step 2: Create or Load Vector Index ---
    index = load_or_create_index(repo_data)
    if not index:
        return {**repo_data, "error": "Failed to create or load the vector index."}

    logger.info(f"Vector index is ready for '{repo_data['full_name']}'.")

    # --- Step 3: Analyze with RAG Engine ---
    ai_analysis = analyze_repository_with_rag(index)
    if not ai_analysis:
        return {**repo_data, "error": "Failed to get a valid analysis from the AI."}
    
    logger.info(f"Successfully generated AI analysis for '{repo_data['full_name']}'.")

    # --- Step 4: Combine and Finalize ---
    # Combine the original fetched data with the new AI-generated analysis
    final_result = {**repo_data, "ai_analysis": ai_analysis}
    
    # We no longer need the full README in the final JSON, as it's in the index.
    final_result.pop("readme_content", None)
    
    return final_result

def main():
    """
    Main execution function for the AI Superpower Collector.
    """
    start_time = time.time()
    logger.info("🚀 Starting AI Superpower Collector...")

    repo_urls = read_repo_urls(config.URL_LIST_FILE)
    if not repo_urls:
        logger.warning("No repository URLs found. Exiting.")
        return

    all_results: List[Dict[str, Any]] = []

    for url in repo_urls:
        result = process_repository(url)
        all_results.append(result)
        # A small delay to be respectful to the GitHub API
        time.sleep(1)

    # --- Save all results to the final JSON file in one go ---
    save_to_json(all_results, config.OUTPUT_JSON_FILE)
    
    end_time = time.time()
    logger.info(f"🎉 Processing complete for {len(all_results)} repositories.")
    logger.info(f"Total execution time: {end_time - start_time:.2f} seconds.")
    logger.info(f"Results saved to '{config.OUTPUT_JSON_FILE}'.")

if __name__ == "__main__":
    main()