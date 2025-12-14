"""
Data fetching module for portfolio optimizer.
Retrieves historical stock data from Yahoo Finance.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def fetch_stock_data(
    tickers: list[str],
    start_date: datetime,
    end_date: datetime
) -> pd.DataFrame:
    """
    Fetch adjusted close prices for multiple stocks.

    Args:
        tickers: List of stock ticker symbols
        start_date: Start date for historical data
        end_date: End date for historical data

    Returns:
        DataFrame with adjusted close prices, indexed by date
    """
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    # Handle single ticker case
    if len(tickers) == 1:
        prices = data['Close'].to_frame(name=tickers[0])
    else:
        prices = data['Close']

    return prices.dropna()


def validate_tickers(tickers: list[str]) -> tuple[list[str], list[str]]:
    """
    Validate ticker symbols by attempting to fetch recent data.

    Args:
        tickers: List of ticker symbols to validate

    Returns:
        Tuple of (valid_tickers, invalid_tickers)
    """
    valid = []
    invalid = []

    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5d")
            if len(hist) > 0:
                valid.append(ticker)
            else:
                invalid.append(ticker)
        except Exception:
            invalid.append(ticker)

    return valid, invalid


def get_stock_info(ticker: str) -> dict:
    """
    Get basic information about a stock.

    Args:
        ticker: Stock ticker symbol

    Returns:
        Dictionary with stock information
    """
    stock = yf.Ticker(ticker)
    info = stock.info

    return {
        'name': info.get('longName', ticker),
        'sector': info.get('sector', 'N/A'),
        'industry': info.get('industry', 'N/A'),
        'market_cap': info.get('marketCap', 'N/A'),
        'currency': info.get('currency', 'USD')
    }
