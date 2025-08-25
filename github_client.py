import requests
import logging
import base64
from typing import Dict, Any, Optional
from urllib.parse import urlparse

# Configure a logger for this module
logger = logging.getLogger(__name__)

def get_repo_name_from_url(url: str) -> Optional[str]:
    """
    Parses a GitHub URL to extract the 'owner/repo' name.
    Example: "https://github.com/dair-ai/Prompt-Engineering-Guide" -> "dair-ai/Prompt-Engineering-Guide"
    """
    try:
        path = urlparse(url).path
        # The path will be '/owner/repo', so we strip the leading '/'
        parts = path.strip('/').split('/')
        if len(parts) >= 2 and parts[0] and parts[1]:
            return f"{parts[0]}/{parts[1]}"
        return None
    except Exception:
        logger.error(f"Could not parse repository name from URL: {url}")
        return None

def fetch_github_repo_data(repo_name: str) -> Optional[Dict[str, Any]]:
    """
    Fetches key information for a repository using the public GitHub API.

    This function retrieves both the main repository metadata and the decoded
    content of its README file.

    Args:
        repo_name: The repository identifier in "owner/repo" format.

    Returns:
        A dictionary containing cleaned repository data, or None if an error occurs.
    """
    logger.info(f"Fetching data for GitHub repo: {repo_name}...")
    repo_api_url = f"https://api.github.com/repos/{repo_name}"
    readme_api_url = f"https://api.github.com/repos/{repo_name}/readme"
    
    headers = {
        "Accept": "application/vnd.github.v3+json",
        # Consider adding a GitHub API token for higher rate limits if needed
        # "Authorization": f"token {YOUR_GITHUB_TOKEN}"
    }
    
    try:
        # --- 1. Fetch main repository data ---
        repo_response = requests.get(repo_api_url, headers=headers, timeout=30)
        repo_response.raise_for_status()
        repo_data = repo_response.json()

        # --- 2. Fetch README data ---
        readme_response = requests.get(readme_api_url, headers=headers, timeout=30)
        readme_response.raise_for_status()
        readme_data = readme_response.json()

        # --- 3. Decode README content from Base64 ---
        readme_content = base64.b64decode(readme_data.get('content', '')).decode('utf-8')
        
        # --- 4. Assemble the final, clean data object ---
        cleaned_data = {
            "name": repo_data.get("name"),
            "full_name": repo_data.get("full_name"),
            "owner": repo_data.get("owner", {}).get("login"),
            "description": repo_data.get("description", "No description provided."),
            "stars": repo_data.get("stargazers_count"),
            "language": repo_data.get("language"),
            "url": repo_data.get("html_url"),
            "readme_content": readme_content
        }
        
        logger.info(f"Successfully fetched and processed data for {repo_name}.")
        return cleaned_data

    except requests.exceptions.HTTPError as e:
        logger.error(f"API request failed for {repo_name}: HTTP {e.response.status_code}. Check if repository is public.")
        return None
    except requests.exceptions.RequestException as e:
        logger.error(f"A network error occurred for {repo_name}: {e}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred while fetching data for {repo_name}: {e}")
        return None