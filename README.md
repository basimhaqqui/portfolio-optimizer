# Portfolio Optimizer

A Mean-Variance Portfolio Optimization tool built with Streamlit, implementing Modern Portfolio Theory (Markowitz, 1952).

## Features

- **Efficient Frontier Visualization**: Interactive plot showing optimal risk-return tradeoffs
- **Monte Carlo Simulation**: 5,000+ random portfolios to visualize the feasible set
- **Optimal Portfolio Calculation**:
  - Maximum Sharpe Ratio portfolio
  - Minimum Volatility portfolio
- **Stock Analysis**:
  - Normalized price charts
  - Correlation heatmap
  - Individual stock metrics
- **Real-time Data**: Pulls historical prices from Yahoo Finance

## Tech Stack

- **Python 3.10+**
- **Streamlit** - Web interface
- **yfinance** - Market data
- **pandas/numpy** - Data analysis
- **scipy** - Optimization
- **plotly** - Interactive visualizations

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/portfolio-optimizer.git
cd portfolio-optimizer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## How It Works

### Modern Portfolio Theory

The optimizer uses Mean-Variance Optimization to find portfolios that maximize return for a given level of risk (or minimize risk for a given return).

**Key Formulas:**

- **Expected Portfolio Return**: $E(R_p) = \sum_{i} w_i \cdot E(R_i)$
- **Portfolio Variance**: $\sigma_p^2 = \mathbf{w}^T \Sigma \mathbf{w}$
- **Sharpe Ratio**: $SR = \frac{E(R_p) - R_f}{\sigma_p}$

### Efficient Frontier

The efficient frontier represents the set of optimal portfolios. The optimizer:

1. Calculates annualized returns and covariance matrix
2. Uses scipy.optimize to find minimum variance portfolio for each target return
3. Identifies the maximum Sharpe ratio portfolio (tangency portfolio)

## Project Structure

```
portfolio-optimizer/
├── app.py              # Streamlit application
├── optimizer.py        # Portfolio optimization logic
├── data_fetcher.py     # Yahoo Finance data retrieval
├── requirements.txt    # Python dependencies
└── README.md           # Documentation
```

## Deployment

Deploy to Streamlit Cloud:

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Deploy

## Limitations

- Historical returns do not guarantee future performance
- Assumes normal distribution of returns
- Does not account for transaction costs
- No short selling allowed (weights constrained to 0-1)

## License

MIT
