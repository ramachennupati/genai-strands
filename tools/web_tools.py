"""
web_tools.py - Web search and content fetching tools for Strands Agents

These tools provide web search and webpage content retrieval capabilities.
"""

import requests
from bs4 import BeautifulSoup
from strands import tool
from datetime import datetime
import re


@tool
def web_search(query: str, num_results: int = 5) -> dict:
    """
    Search the web for information (simulated - replace with actual search API).

    Args:
        query: Search query string
        num_results: Number of results to return (default 5)

    Returns:
        Dictionary with search results

    Note: In production, integrate with Google Custom Search, Bing Search, or SerpAPI
    """
    # This is a placeholder - in production, use an actual search API
    # Example integration with SerpAPI or Google Custom Search would go here

    return {
        "query": query,
        "timestamp": datetime.now().isoformat(),
        "note": "Web search requires API integration. Configure SERP_API_KEY or GOOGLE_SEARCH_API_KEY.",
        "suggestion": "For production, integrate with:",
        "options": [
            "Google Custom Search API",
            "Bing Search API",
            "SerpAPI",
            "Brave Search API"
        ],
        "results": []
    }


@tool
def fetch_webpage(url: str, extract_text: bool = True) -> dict:
    """
    Fetch and parse content from a webpage.

    Args:
        url: The URL to fetch
        extract_text: If True, extract clean text; if False, return raw HTML

    Returns:
        Dictionary with page title, content, and metadata
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }

        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Extract title
        title = soup.title.string if soup.title else "No title"

        # Extract meta description
        meta_desc = ""
        meta_tag = soup.find('meta', attrs={'name': 'description'})
        if meta_tag:
            meta_desc = meta_tag.get('content', '')

        # Extract main content
        if extract_text:
            # Remove script and style elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                element.decompose()

            # Get text
            text = soup.get_text(separator='\n', strip=True)

            # Clean up whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            text = '\n'.join(lines)

            # Truncate if too long
            if len(text) > 5000:
                text = text[:5000] + "... [truncated]"

            content = text
        else:
            content = str(soup)

        return {
            "url": url,
            "title": title,
            "description": meta_desc,
            "content": content,
            "content_length": len(content),
            "fetched_at": datetime.now().isoformat()
        }

    except requests.exceptions.Timeout:
        return {"error": f"Timeout fetching {url}"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to fetch {url}: {str(e)}"}
    except Exception as e:
        return {"error": f"Error processing {url}: {str(e)}"}


@tool
def extract_financial_news(ticker: str) -> dict:
    """
    Extract recent financial news for a stock ticker.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA')

    Returns:
        Dictionary with recent news articles
    """
    try:
        import yfinance as yf

        stock = yf.Ticker(ticker.upper())
        news = stock.news

        if not news:
            return {
                "ticker": ticker.upper(),
                "news": [],
                "message": "No recent news found"
            }

        articles = []
        for article in news[:10]:  # Limit to 10 articles
            articles.append({
                "title": article.get('title', 'No title'),
                "publisher": article.get('publisher', 'Unknown'),
                "link": article.get('link', ''),
                "published": article.get('providerPublishTime', ''),
                "type": article.get('type', 'article'),
            })

        return {
            "ticker": ticker.upper(),
            "news_count": len(articles),
            "news": articles,
            "fetched_at": datetime.now().isoformat()
        }

    except Exception as e:
        return {"error": f"Failed to get news for {ticker}: {str(e)}"}
