"""
stock_tools.py - Custom stock analysis tools for Strands Agents

These tools provide real-time stock data and analysis capabilities
using yfinance and pandas.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from strands import tool


@tool
def get_stock_price(ticker: str) -> dict:
    """
    Get the current stock price and basic quote information.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')

    Returns:
        Dictionary with current price, change, volume, and market cap
    """
    try:
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        # Get current price data
        current_price = info.get('currentPrice') or info.get('regularMarketPrice', 0)
        previous_close = info.get('previousClose', 0)
        change = current_price - previous_close if previous_close else 0
        change_pct = (change / previous_close * 100) if previous_close else 0

        return {
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "previous_close": round(previous_close, 2),
            "change": round(change, 2),
            "change_percent": round(change_pct, 2),
            "volume": info.get('volume', 0),
            "market_cap": info.get('marketCap', 0),
            "fifty_two_week_high": info.get('fiftyTwoWeekHigh', 0),
            "fifty_two_week_low": info.get('fiftyTwoWeekLow', 0),
            "currency": info.get('currency', 'USD'),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {"error": f"Failed to get stock price for {ticker}: {str(e)}"}


@tool
def get_stock_info(ticker: str) -> dict:
    """
    Get detailed company information for a stock.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')

    Returns:
        Dictionary with company details, financials, and key metrics
    """
    try:
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        return {
            "ticker": ticker.upper(),
            "name": info.get('longName', 'N/A'),
            "sector": info.get('sector', 'N/A'),
            "industry": info.get('industry', 'N/A'),
            "description": info.get('longBusinessSummary', 'N/A')[:500] + "...",
            "website": info.get('website', 'N/A'),
            "employees": info.get('fullTimeEmployees', 0),
            "country": info.get('country', 'N/A'),
            "financials": {
                "market_cap": info.get('marketCap', 0),
                "enterprise_value": info.get('enterpriseValue', 0),
                "pe_ratio": info.get('trailingPE', 0),
                "forward_pe": info.get('forwardPE', 0),
                "peg_ratio": info.get('pegRatio', 0),
                "price_to_book": info.get('priceToBook', 0),
                "revenue": info.get('totalRevenue', 0),
                "gross_profit": info.get('grossProfits', 0),
                "ebitda": info.get('ebitda', 0),
                "net_income": info.get('netIncomeToCommon', 0),
                "profit_margin": info.get('profitMargins', 0),
                "operating_margin": info.get('operatingMargins', 0),
            },
            "dividends": {
                "dividend_rate": info.get('dividendRate', 0),
                "dividend_yield": info.get('dividendYield', 0),
                "payout_ratio": info.get('payoutRatio', 0),
            },
            "analyst_ratings": {
                "target_mean": info.get('targetMeanPrice', 0),
                "target_high": info.get('targetHighPrice', 0),
                "target_low": info.get('targetLowPrice', 0),
                "recommendation": info.get('recommendationKey', 'N/A'),
                "num_analysts": info.get('numberOfAnalystOpinions', 0),
            }
        }
    except Exception as e:
        return {"error": f"Failed to get stock info for {ticker}: {str(e)}"}


@tool
def get_stock_history(ticker: str, period: str = "1mo") -> dict:
    """
    Get historical price data for a stock.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')
        period: Time period - '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', 'max'

    Returns:
        Dictionary with historical prices and performance metrics
    """
    try:
        stock = yf.Ticker(ticker.upper())
        hist = stock.history(period=period)

        if hist.empty:
            return {"error": f"No historical data found for {ticker}"}

        # Calculate returns
        start_price = hist['Close'].iloc[0]
        end_price = hist['Close'].iloc[-1]
        total_return = ((end_price - start_price) / start_price) * 100

        # Calculate volatility
        daily_returns = hist['Close'].pct_change().dropna()
        volatility = daily_returns.std() * np.sqrt(252) * 100  # Annualized

        # Get high/low
        period_high = hist['High'].max()
        period_low = hist['Low'].min()
        avg_volume = hist['Volume'].mean()

        return {
            "ticker": ticker.upper(),
            "period": period,
            "start_date": hist.index[0].strftime('%Y-%m-%d'),
            "end_date": hist.index[-1].strftime('%Y-%m-%d'),
            "start_price": round(start_price, 2),
            "end_price": round(end_price, 2),
            "total_return_pct": round(total_return, 2),
            "period_high": round(period_high, 2),
            "period_low": round(period_low, 2),
            "average_volume": int(avg_volume),
            "annualized_volatility": round(volatility, 2),
            "trading_days": len(hist),
            "recent_prices": [
                {"date": idx.strftime('%Y-%m-%d'), "close": round(row['Close'], 2)}
                for idx, row in hist.tail(5).iterrows()
            ]
        }
    except Exception as e:
        return {"error": f"Failed to get history for {ticker}: {str(e)}"}


@tool
def calculate_technical_indicators(ticker: str) -> dict:
    """
    Calculate technical analysis indicators for a stock.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')

    Returns:
        Dictionary with RSI, MACD, moving averages, and other indicators
    """
    try:
        stock = yf.Ticker(ticker.upper())
        hist = stock.history(period="6mo")

        if hist.empty or len(hist) < 50:
            return {"error": f"Insufficient data for technical analysis of {ticker}"}

        close = hist['Close']

        # Moving Averages
        sma_20 = close.rolling(window=20).mean().iloc[-1]
        sma_50 = close.rolling(window=50).mean().iloc[-1]
        sma_200 = close.rolling(window=200).mean().iloc[-1] if len(close) >= 200 else None
        ema_12 = close.ewm(span=12, adjust=False).mean().iloc[-1]
        ema_26 = close.ewm(span=26, adjust=False).mean().iloc[-1]

        # RSI (14-day)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs.iloc[-1]))

        # MACD
        macd_line = ema_12 - ema_26
        signal_line = close.ewm(span=9, adjust=False).mean().iloc[-1]

        # Bollinger Bands
        bb_middle = sma_20
        bb_std = close.rolling(window=20).std().iloc[-1]
        bb_upper = bb_middle + (2 * bb_std)
        bb_lower = bb_middle - (2 * bb_std)

        current_price = close.iloc[-1]

        # Determine signals
        signals = []
        if current_price > sma_50:
            signals.append("Above 50-day SMA (Bullish)")
        else:
            signals.append("Below 50-day SMA (Bearish)")

        if rsi > 70:
            signals.append("RSI Overbought (>70)")
        elif rsi < 30:
            signals.append("RSI Oversold (<30)")
        else:
            signals.append("RSI Neutral")

        if current_price > bb_upper:
            signals.append("Above Upper Bollinger Band")
        elif current_price < bb_lower:
            signals.append("Below Lower Bollinger Band")

        return {
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "moving_averages": {
                "sma_20": round(sma_20, 2),
                "sma_50": round(sma_50, 2),
                "sma_200": round(sma_200, 2) if sma_200 else "N/A",
                "ema_12": round(ema_12, 2),
                "ema_26": round(ema_26, 2),
            },
            "momentum": {
                "rsi_14": round(rsi, 2),
                "macd_line": round(macd_line, 4),
            },
            "bollinger_bands": {
                "upper": round(bb_upper, 2),
                "middle": round(bb_middle, 2),
                "lower": round(bb_lower, 2),
            },
            "signals": signals,
            "analysis_date": datetime.now().strftime('%Y-%m-%d')
        }
    except Exception as e:
        return {"error": f"Failed to calculate indicators for {ticker}: {str(e)}"}


@tool
def get_earnings_info(ticker: str) -> dict:
    """
    Get earnings information and upcoming earnings date for a stock.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')

    Returns:
        Dictionary with earnings history and next earnings date
    """
    try:
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        # Get earnings dates
        calendar = stock.calendar
        earnings_dates = stock.earnings_dates

        # Get recent earnings history
        earnings_hist = stock.earnings_history

        # Format earnings data
        earnings_data = {
            "ticker": ticker.upper(),
            "name": info.get('longName', 'N/A'),
            "trailing_eps": info.get('trailingEps', 0),
            "forward_eps": info.get('forwardEps', 0),
            "pe_ratio": info.get('trailingPE', 0),
            "forward_pe": info.get('forwardPE', 0),
        }

        # Add calendar info if available
        if calendar is not None and not calendar.empty:
            if 'Earnings Date' in calendar.index:
                earnings_data["next_earnings_date"] = str(calendar.loc['Earnings Date'].iloc[0])
            if 'Earnings Average' in calendar.index:
                earnings_data["earnings_estimate"] = calendar.loc['Earnings Average'].iloc[0]
            if 'Revenue Average' in calendar.index:
                earnings_data["revenue_estimate"] = calendar.loc['Revenue Average'].iloc[0]

        # Add recent earnings if available
        if earnings_dates is not None and not earnings_dates.empty:
            recent_earnings = []
            for date, row in earnings_dates.head(4).iterrows():
                recent_earnings.append({
                    "date": date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date),
                    "eps_estimate": row.get('EPS Estimate', None),
                    "reported_eps": row.get('Reported EPS', None),
                    "surprise_pct": row.get('Surprise(%)', None),
                })
            earnings_data["recent_earnings"] = recent_earnings

        return earnings_data

    except Exception as e:
        return {"error": f"Failed to get earnings info for {ticker}: {str(e)}"}
