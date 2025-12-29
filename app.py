"""
Portfolio Optimizer - Streamlit Web Application
Mean-Variance Optimization using Modern Portfolio Theory
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

from data_fetcher import fetch_stock_data, validate_tickers
from optimizer import (
    calculate_returns,
    calculate_annual_returns,
    calculate_covariance_matrix,
    optimize_portfolio,
    calculate_efficient_frontier,
    generate_random_portfolios,
    portfolio_performance
)


# Page configuration
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Portfolio Optimizer")
st.markdown("*Mean-Variance Optimization using Modern Portfolio Theory*")

# Sidebar inputs
st.sidebar.header("Configuration")

# Default tickers
default_tickers = "AAPL, MSFT, GOOGL, AMZN, NVDA"
tickers_input = st.sidebar.text_area(
    "Enter Stock Tickers (comma-separated)",
    value=default_tickers,
    help="Enter ticker symbols separated by commas"
)

# Parse tickers
tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

# Date range
col1, col2 = st.sidebar.columns(2)
end_date = datetime.today()
start_date = end_date - timedelta(days=365 * 3)

with col1:
    start_date = st.date_input("Start Date", value=start_date)
with col2:
    end_date = st.date_input("End Date", value=end_date)

# Risk-free rate
risk_free_rate = st.sidebar.slider(
    "Risk-Free Rate (%)",
    min_value=0.0,
    max_value=10.0,
    value=4.0,
    step=0.25,
    help="Current T-bill rate for Sharpe ratio calculation"
) / 100

# Number of random portfolios for visualization
num_portfolios = st.sidebar.slider(
    "Monte Carlo Simulations",
    min_value=1000,
    max_value=10000,
    value=5000,
    step=1000
)

# Run optimization button
run_optimization = st.sidebar.button("🚀 Optimize Portfolio", type="primary")

if run_optimization and len(tickers) >= 2:
    with st.spinner("Fetching data and optimizing..."):
        # Validate tickers
        valid_tickers, invalid_tickers = validate_tickers(tickers)

        if invalid_tickers:
            st.warning(f"Invalid tickers removed: {', '.join(invalid_tickers)}")

        if len(valid_tickers) < 2:
            st.error("Please enter at least 2 valid ticker symbols.")
            st.stop()

        # Fetch data
        prices = fetch_stock_data(valid_tickers, start_date, end_date)

        if prices.empty:
            st.error("Could not fetch data. Please check your ticker symbols.")
            st.stop()

        # Calculate returns and statistics
        returns = calculate_returns(prices)
        mean_returns = calculate_annual_returns(returns)
        cov_matrix = calculate_covariance_matrix(returns)

        # Display price chart
        st.subheader("Historical Prices (Normalized)")
        normalized_prices = prices / prices.iloc[0] * 100
        fig_prices = px.line(
            normalized_prices,
            title="Normalized Price Performance (Base = 100)"
        )
        fig_prices.update_layout(
            xaxis_title="Date",
            yaxis_title="Normalized Price",
            legend_title="Ticker",
            hovermode="x unified"
        )
        st.plotly_chart(fig_prices, use_container_width=True)

        # Correlation heatmap
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Correlation Matrix")
            corr_matrix = returns.corr()
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                aspect="auto"
            )
            fig_corr.update_layout(
                xaxis_title="",
                yaxis_title=""
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        with col2:
            st.subheader("Individual Stock Metrics")
            stock_metrics = pd.DataFrame({
                'Annual Return': mean_returns * 100,
                'Annual Volatility': (returns.std() * np.sqrt(252)) * 100,
                'Sharpe Ratio': (mean_returns - risk_free_rate) / (returns.std() * np.sqrt(252))
            }).round(2)
            stock_metrics['Annual Return'] = stock_metrics['Annual Return'].apply(lambda x: f"{x:.2f}%")
            stock_metrics['Annual Volatility'] = stock_metrics['Annual Volatility'].apply(lambda x: f"{x:.2f}%")
            st.dataframe(stock_metrics, use_container_width=True)

        # Optimize portfolios
        max_sharpe = optimize_portfolio(mean_returns, cov_matrix, risk_free_rate, 'sharpe')
        min_vol = optimize_portfolio(mean_returns, cov_matrix, risk_free_rate, 'min_vol')

        # Generate random portfolios
        random_portfolios = generate_random_portfolios(
            mean_returns, cov_matrix, risk_free_rate, num_portfolios
        )

        # Calculate efficient frontier
        efficient_frontier = calculate_efficient_frontier(
            mean_returns, cov_matrix, risk_free_rate, 100
        )

        # Efficient Frontier Plot
        st.subheader("Efficient Frontier")

        fig_frontier = go.Figure()

        # Random portfolios scatter
        fig_frontier.add_trace(go.Scatter(
            x=random_portfolios['volatility'] * 100,
            y=random_portfolios['return'] * 100,
            mode='markers',
            marker=dict(
                size=5,
                color=random_portfolios['sharpe_ratio'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sharpe Ratio")
            ),
            name='Random Portfolios',
            hovertemplate='Return: %{y:.2f}%<br>Volatility: %{x:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>'
        ))

        # Efficient frontier line
        fig_frontier.add_trace(go.Scatter(
            x=efficient_frontier['volatility'] * 100,
            y=efficient_frontier['return'] * 100,
            mode='lines',
            line=dict(color='red', width=3),
            name='Efficient Frontier'
        ))

        # Max Sharpe portfolio
        fig_frontier.add_trace(go.Scatter(
            x=[max_sharpe['volatility'] * 100],
            y=[max_sharpe['return'] * 100],
            mode='markers',
            marker=dict(size=20, color='gold', symbol='star'),
            name=f"Max Sharpe ({max_sharpe['sharpe_ratio']:.2f})"
        ))

        # Min volatility portfolio
        fig_frontier.add_trace(go.Scatter(
            x=[min_vol['volatility'] * 100],
            y=[min_vol['return'] * 100],
            mode='markers',
            marker=dict(size=20, color='green', symbol='diamond'),
            name=f"Min Volatility ({min_vol['volatility']*100:.1f}%)"
        ))

        # Individual stocks
        for ticker in valid_tickers:
            stock_ret = mean_returns[ticker] * 100
            stock_vol = returns[ticker].std() * np.sqrt(252) * 100
            fig_frontier.add_trace(go.Scatter(
                x=[stock_vol],
                y=[stock_ret],
                mode='markers+text',
                marker=dict(size=12, symbol='circle'),
                text=[ticker],
                textposition='top center',
                name=ticker
            ))

        fig_frontier.update_layout(
            xaxis_title="Annual Volatility (%)",
            yaxis_title="Annual Return (%)",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            hovermode="closest"
        )
        st.plotly_chart(fig_frontier, use_container_width=True)

        # Optimal Portfolios
        st.subheader("Optimal Portfolios")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### ⭐ Maximum Sharpe Ratio Portfolio")
            st.metric("Expected Annual Return", f"{max_sharpe['return']*100:.2f}%")
            st.metric("Annual Volatility", f"{max_sharpe['volatility']*100:.2f}%")
            st.metric("Sharpe Ratio", f"{max_sharpe['sharpe_ratio']:.2f}")

            # Weights
            weights_df = pd.DataFrame({
                'Ticker': valid_tickers,
                'Weight': max_sharpe['weights']
            })
            weights_df['Weight %'] = (weights_df['Weight'] * 100).round(2)
            weights_df = weights_df[weights_df['Weight'] > 0.001].sort_values('Weight', ascending=False)

            fig_pie1 = px.pie(
                weights_df,
                values='Weight',
                names='Ticker',
                title='Portfolio Allocation'
            )
            st.plotly_chart(fig_pie1, use_container_width=True)

            st.dataframe(
                weights_df[['Ticker', 'Weight %']].reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

        with col2:
            st.markdown("### 🛡️ Minimum Volatility Portfolio")
            st.metric("Expected Annual Return", f"{min_vol['return']*100:.2f}%")
            st.metric("Annual Volatility", f"{min_vol['volatility']*100:.2f}%")
            st.metric("Sharpe Ratio", f"{min_vol['sharpe_ratio']:.2f}")

            # Weights
            weights_df2 = pd.DataFrame({
                'Ticker': valid_tickers,
                'Weight': min_vol['weights']
            })
            weights_df2['Weight %'] = (weights_df2['Weight'] * 100).round(2)
            weights_df2 = weights_df2[weights_df2['Weight'] > 0.001].sort_values('Weight', ascending=False)

            fig_pie2 = px.pie(
                weights_df2,
                values='Weight',
                names='Ticker',
                title='Portfolio Allocation'
            )
            st.plotly_chart(fig_pie2, use_container_width=True)

            st.dataframe(
                weights_df2[['Ticker', 'Weight %']].reset_index(drop=True),
                use_container_width=True,
                hide_index=True
            )

        # Portfolio comparison
        st.subheader("Portfolio Comparison")

        comparison_data = {
            'Metric': ['Expected Return', 'Volatility', 'Sharpe Ratio'],
            'Max Sharpe': [
                f"{max_sharpe['return']*100:.2f}%",
                f"{max_sharpe['volatility']*100:.2f}%",
                f"{max_sharpe['sharpe_ratio']:.2f}"
            ],
            'Min Volatility': [
                f"{min_vol['return']*100:.2f}%",
                f"{min_vol['volatility']*100:.2f}%",
                f"{min_vol['sharpe_ratio']:.2f}"
            ],
            'Equal Weight': [
                f"{portfolio_performance(np.array([1/len(valid_tickers)]*len(valid_tickers)), mean_returns, cov_matrix, risk_free_rate)[0]*100:.2f}%",
                f"{portfolio_performance(np.array([1/len(valid_tickers)]*len(valid_tickers)), mean_returns, cov_matrix, risk_free_rate)[1]*100:.2f}%",
                f"{portfolio_performance(np.array([1/len(valid_tickers)]*len(valid_tickers)), mean_returns, cov_matrix, risk_free_rate)[2]:.2f}"
            ]
        }
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        # Theory explanation
        with st.expander("📚 Understanding Modern Portfolio Theory"):
            st.markdown("""
            **Modern Portfolio Theory (MPT)** was developed by Harry Markowitz in 1952 and is
            fundamental to the CFA curriculum.

            **Key Concepts:**

            - **Efficient Frontier**: The set of optimal portfolios offering the highest expected
              return for a given level of risk. Portfolios below the frontier are suboptimal.

            - **Diversification**: By combining assets with low correlation, you can reduce
              portfolio risk without sacrificing expected return.

            - **Sharpe Ratio**: Measures risk-adjusted return: (Rp - Rf) / σp. Higher is better.

            - **Minimum Variance Portfolio**: The portfolio with the lowest possible risk.

            **Assumptions of MPT:**
            - Returns are normally distributed
            - Investors are risk-averse
            - Markets are efficient
            - No transaction costs or taxes

            **Limitations:**
            - Historical data may not predict future performance
            - Assumes static correlations (which change in market stress)
            - Doesn't account for tail risks (fat tails)
            """)

elif run_optimization and len(tickers) < 2:
    st.error("Please enter at least 2 ticker symbols to optimize a portfolio.")

else:
    st.info("👈 Enter stock tickers in the sidebar and click 'Optimize Portfolio' to begin.")

    # Show example
    st.markdown("""
    ### How to Use
    1. Enter stock ticker symbols separated by commas (e.g., AAPL, MSFT, GOOGL)
    2. Select your date range for historical analysis
    3. Adjust the risk-free rate (current T-bill rate)
    4. Click **Optimize Portfolio** to see results

    ### What You'll Get
    - **Efficient Frontier** visualization with Monte Carlo simulation
    - **Maximum Sharpe Ratio** portfolio - best risk-adjusted returns
    - **Minimum Volatility** portfolio - lowest risk option
    - **Correlation analysis** between your selected stocks
    - **Performance metrics** including Sharpe ratio, volatility, and expected returns
    """)

# Footer
st.markdown("---")
st.markdown(
    "*Built with Streamlit | Data from Yahoo Finance | "
    "Based on Modern Portfolio Theory (Markowitz, 1952)*"
)
