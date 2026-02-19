"""
Custom tools for Strands Agents
"""

from .stock_tools import (
    get_stock_price,
    get_stock_info,
    get_stock_history,
    calculate_technical_indicators,
    get_earnings_info,
)

from .web_tools import (
    web_search,
    fetch_webpage,
)

__all__ = [
    "get_stock_price",
    "get_stock_info",
    "get_stock_history",
    "calculate_technical_indicators",
    "get_earnings_info",
    "web_search",
    "fetch_webpage",
]
