"""
02_stock_analyst_agent.py - AI Stock Analyst Agent with AWS Bedrock

This example demonstrates:
- Creating a specialized stock analysis agent
- Using custom tools for real-time stock data
- Technical analysis with AI interpretation
- Investment recommendations

Prerequisites:
- AWS credentials configured
- Claude 4 Sonnet enabled in Bedrock (us-west-2)
- yfinance installed
"""

import os
from strands import Agent
from strands.models.bedrock import BedrockModel
from tools.stock_tools import (
    get_stock_price,
    get_stock_info,
    get_stock_history,
    calculate_technical_indicators,
    get_earnings_info,
)
from tools.web_tools import extract_financial_news

# Set AWS region
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")

# Stock Analyst System Prompt
STOCK_ANALYST_PROMPT = """You are an expert financial analyst and investment advisor with deep knowledge
of stock markets, technical analysis, and fundamental analysis.

Your capabilities:
1. Get real-time stock prices and quotes
2. Analyze company fundamentals (P/E, revenue, margins, etc.)
3. Calculate and interpret technical indicators (RSI, MACD, Moving Averages)
4. Review historical performance
5. Check upcoming earnings and analyst estimates
6. Retrieve recent news

When analyzing stocks, you should:
- Always start by getting the current price and basic info
- Look at both technical and fundamental factors
- Consider recent news and upcoming events (earnings)
- Provide balanced analysis with both bull and bear cases
- Give clear, actionable recommendations with risk levels
- Use specific numbers and data to support your analysis

Risk Disclosure: Always remind users that this is not financial advice and they should
do their own research and consider consulting a financial advisor.

Format your analysis clearly with sections for:
- Current Price & Performance
- Fundamental Analysis
- Technical Analysis
- Recent News & Catalysts
- Risks & Considerations
- Recommendation & Price Targets
"""


def create_stock_analyst() -> Agent:
    """Create and configure the stock analyst agent."""

    # Configure Bedrock model (Claude 4 Sonnet)
    model = BedrockModel(
        model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
        region_name="us-west-2",
        # Optional: Configure additional parameters
        temperature=0.3,  # Lower temperature for more factual responses
        max_tokens=4096,
    )

    # Create agent with stock analysis tools
    agent = Agent(
        model=model,
        tools=[
            get_stock_price,
            get_stock_info,
            get_stock_history,
            calculate_technical_indicators,
            get_earnings_info,
            extract_financial_news,
        ],
        system_prompt=STOCK_ANALYST_PROMPT,
    )

    return agent


def analyze_single_stock(agent: Agent, ticker: str):
    """Perform comprehensive analysis of a single stock."""
    print(f"\n{'='*60}")
    print(f"ANALYZING: {ticker.upper()}")
    print("=" * 60)

    prompt = f"""
    Please provide a comprehensive analysis of {ticker.upper()} stock:

    1. First, get the current stock price and company information
    2. Check the stock's historical performance over the last 3 months
    3. Calculate technical indicators (RSI, MACD, moving averages)
    4. Look up earnings information and analyst targets
    5. Get recent news about the company

    Based on all this data, provide your analysis and recommendation.
    """

    response = agent(prompt)
    print(response)
    return response


def compare_stocks(agent: Agent, tickers: list):
    """Compare multiple stocks."""
    print(f"\n{'='*60}")
    print(f"COMPARING: {', '.join(tickers)}")
    print("=" * 60)

    ticker_list = ', '.join(tickers)
    prompt = f"""
    Please compare these stocks: {ticker_list}

    For each stock:
    1. Get current price and key metrics (P/E, Market Cap)
    2. Check 1-month performance
    3. Get RSI and trend direction

    Then provide a comparison table and rank them by investment attractiveness.
    Which would you recommend and why?
    """

    response = agent(prompt)
    print(response)
    return response


def earnings_preview(agent: Agent, ticker: str):
    """Generate an earnings preview report."""
    print(f"\n{'='*60}")
    print(f"EARNINGS PREVIEW: {ticker.upper()}")
    print("=" * 60)

    prompt = f"""
    Generate an earnings preview report for {ticker.upper()}:

    1. Get the company info and current stock price
    2. Check earnings information and analyst estimates
    3. Look at the stock's historical performance
    4. Get recent news about the company

    Based on this, provide:
    - Key metrics to watch
    - Analyst expectations
    - Technical setup going into earnings
    - Potential scenarios (beat/miss/inline)
    - Options market expectations if relevant
    """

    response = agent(prompt)
    print(response)
    return response


def main():
    print("=" * 60)
    print("AI STOCK ANALYST AGENT - AWS Bedrock & Strands")
    print("=" * 60)

    # Create the stock analyst agent
    analyst = create_stock_analyst()

    # Example 1: Analyze a single stock
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Single Stock Analysis")
    print("=" * 60)
    analyze_single_stock(analyst, "NVDA")

    # Example 2: Compare multiple stocks
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Stock Comparison")
    print("=" * 60)
    compare_stocks(analyst, ["AAPL", "MSFT", "GOOGL"])

    # Example 3: Earnings preview
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Earnings Preview")
    print("=" * 60)
    earnings_preview(analyst, "TSLA")

    # Example 4: Interactive mode
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Interactive Query")
    print("=" * 60)

    query = """
    I'm interested in data center and AI infrastructure stocks.
    Can you analyze VRT (Vertiv) and give me:
    1. Current price and valuation metrics
    2. Technical analysis
    3. Recent performance
    4. Your recommendation
    """
    response = analyst(query)
    print(response)

    print("\n" + "=" * 60)
    print("STOCK ANALYST DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
