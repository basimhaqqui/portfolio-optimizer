"""
Portfolio optimization module using Modern Portfolio Theory.
Implements Mean-Variance Optimization and Efficient Frontier calculation.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# Annualization factor (trading days per year)
TRADING_DAYS = 252


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily returns from price data."""
    return prices.pct_change().dropna()


def calculate_annual_returns(returns: pd.DataFrame) -> pd.Series:
    """Calculate annualized mean returns."""
    return returns.mean() * TRADING_DAYS


def calculate_covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate annualized covariance matrix."""
    return returns.cov() * TRADING_DAYS


def portfolio_performance(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02
) -> tuple[float, float, float]:
    """
    Calculate portfolio performance metrics.

    Args:
        weights: Portfolio weights
        mean_returns: Annualized mean returns
        cov_matrix: Annualized covariance matrix
        risk_free_rate: Risk-free rate for Sharpe ratio

    Returns:
        Tuple of (expected_return, volatility, sharpe_ratio)
    """
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_std

    return portfolio_return, portfolio_std, sharpe_ratio


def negative_sharpe_ratio(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02
) -> float:
    """Negative Sharpe ratio for minimization."""
    _, _, sharpe = portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
    return -sharpe


def portfolio_volatility(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02
) -> float:
    """Portfolio volatility for minimization."""
    _, std, _ = portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
    return std


def optimize_portfolio(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
    objective: str = 'sharpe'
) -> dict:
    """
    Find optimal portfolio weights.

    Args:
        mean_returns: Annualized mean returns
        cov_matrix: Annualized covariance matrix
        risk_free_rate: Risk-free rate
        objective: 'sharpe' for max Sharpe, 'min_vol' for minimum volatility

    Returns:
        Dictionary with optimal weights and performance metrics
    """
    num_assets = len(mean_returns)
    initial_weights = np.array([1.0 / num_assets] * num_assets)

    # Constraints: weights sum to 1
    constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}

    # Bounds: no short selling (weights between 0 and 1)
    bounds = tuple((0, 1) for _ in range(num_assets))

    if objective == 'sharpe':
        objective_func = negative_sharpe_ratio
    else:
        objective_func = portfolio_volatility

    result = minimize(
        objective_func,
        initial_weights,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    optimal_weights = result.x
    ret, vol, sharpe = portfolio_performance(
        optimal_weights, mean_returns, cov_matrix, risk_free_rate
    )

    return {
        'weights': optimal_weights,
        'return': ret,
        'volatility': vol,
        'sharpe_ratio': sharpe
    }


def calculate_efficient_frontier(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
    num_portfolios: int = 100
) -> pd.DataFrame:
    """
    Calculate the efficient frontier.

    Args:
        mean_returns: Annualized mean returns
        cov_matrix: Annualized covariance matrix
        risk_free_rate: Risk-free rate
        num_portfolios: Number of points on the frontier

    Returns:
        DataFrame with frontier portfolios
    """
    num_assets = len(mean_returns)

    # Find min and max return portfolios
    min_vol_portfolio = optimize_portfolio(
        mean_returns, cov_matrix, risk_free_rate, 'min_vol'
    )

    # Target returns range
    target_returns = np.linspace(
        min_vol_portfolio['return'],
        mean_returns.max(),
        num_portfolios
    )

    frontier_volatility = []
    frontier_weights = []

    for target_return in target_returns:
        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x, tr=target_return: np.dot(x, mean_returns) - tr}
        ]
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_weights = np.array([1.0 / num_assets] * num_assets)

        result = minimize(
            portfolio_volatility,
            initial_weights,
            args=(mean_returns, cov_matrix, risk_free_rate),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        if result.success:
            frontier_volatility.append(result.fun)
            frontier_weights.append(result.x)
        else:
            frontier_volatility.append(np.nan)
            frontier_weights.append(None)

    return pd.DataFrame({
        'return': target_returns,
        'volatility': frontier_volatility,
        'weights': frontier_weights
    }).dropna()


def generate_random_portfolios(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
    num_portfolios: int = 5000
) -> pd.DataFrame:
    """
    Generate random portfolios for Monte Carlo visualization.

    Args:
        mean_returns: Annualized mean returns
        cov_matrix: Annualized covariance matrix
        risk_free_rate: Risk-free rate
        num_portfolios: Number of random portfolios

    Returns:
        DataFrame with random portfolio metrics
    """
    num_assets = len(mean_returns)
    results = []

    for _ in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= weights.sum()

        ret, vol, sharpe = portfolio_performance(
            weights, mean_returns, cov_matrix, risk_free_rate
        )

        results.append({
            'return': ret,
            'volatility': vol,
            'sharpe_ratio': sharpe,
            'weights': weights
        })

    return pd.DataFrame(results)
