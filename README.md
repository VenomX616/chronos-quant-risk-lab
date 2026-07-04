# Chronos Quant Risk Lab

An end-to-end quantitative forecasting and risk analytics framework combining **Amazon Chronos-T5**, walk-forward backtesting, hybrid volatility estimation, Geometric Brownian Motion Monte Carlo simulation, VaR/CVaR analytics, and interactive 3D risk visualization.

> **Disclaimer:** This project is intended for educational and research purposes only. It does not constitute financial advice or a production trading system.

---

## Overview

Traditional financial forecasting workflows often require extensive feature engineering and repeated tuning of statistical models. This project explores a different approach: using a pretrained time-series foundation model as the forecasting engine, then surrounding it with quantitative validation and risk controls.

The system uses **Amazon Chronos-T5** to generate probabilistic stock-price forecasts and integrates those forecasts into a broader framework for:

* point-in-time walk-forward evaluation,
* naive baseline comparison,
* historical and AI-implied volatility estimation,
* Monte Carlo scenario generation,
* Value at Risk and Conditional Value at Risk,
* drawdown analysis,
* interactive uncertainty visualization.

The objective is not to treat a raw AI forecast as a trading strategy. The focus is on building the statistical guardrails, backtesting logic, simulation framework, and risk analytics required to evaluate model outputs more rigorously.

---

## Key Features

### Chronos-T5 Probabilistic Forecasting

Uses a pretrained Chronos-T5 model to generate multiple possible future price trajectories rather than a single deterministic prediction.

The forecast distribution is summarized into:

* Median forecast
* Lower quantile bound
* Upper quantile bound
* 80% prediction interval

### Walk-Forward Backtesting

Implements point-in-time rolling evaluation where each forecast uses only information available at the forecast origin.

Current evaluation includes:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Mean Absolute Percentage Error (MAPE)
* Directional Accuracy
* Prediction Interval Coverage

Chronos is also compared against a **naive persistence baseline**:

```text
Future Price = Last Observed Price
```

This prevents low price-level error from being interpreted as evidence of forecasting skill without a meaningful benchmark.

### Hybrid Volatility Estimation

Combines two annualized return-volatility estimates:

* Historical realized volatility from recent log returns
* AI-implied volatility derived from the distribution of Chronos forecast paths

The current implementation uses a configurable weighted blend:

```text
Hybrid Volatility
    = 0.70 × Historical Volatility
    + 0.30 × AI-Implied Volatility
```

The weights are explicit modeling assumptions and can be replaced with out-of-sample calibrated values in future work.

### AI-Guided Monte Carlo Simulation

Uses a Geometric Brownian Motion simulation engine with:

* Chronos-derived drift estimate
* Hybrid annualized volatility
* 1,000 parallel simulated market paths
* 252 trading-day horizon
* Reproducible random seed

The simulation follows the GBM process:

```text
S(t + Δt) = S(t) × exp[
    (μ - 0.5σ²)Δt
    + σ√Δt Z
]
```

where:

* `μ` = annualized drift estimate
* `σ` = hybrid annualized volatility
* `Z` = standard normal random shock
* `Δt` = one trading-day time step

### Quantitative Risk Analytics

Derives downside-risk metrics from the Monte Carlo terminal return distribution:

* 95% Value at Risk
* 99% Value at Risk
* 95% Conditional Value at Risk
* 99% Conditional Value at Risk
* Probability of Loss
* Expected Terminal Price
* Median Terminal Price
* 5th and 95th Percentile Terminal Prices
* Worst Simulated Drawdown
* Average Maximum Drawdown
* Median Maximum Drawdown

VaR and CVaR are reported as positive loss magnitudes.

### Interactive 3D Risk Surface

Transforms the Monte Carlo simulation matrix into a time-varying percentile surface:

```text
Trading Day × Distribution Percentile × Simulated Price
```

This produces an interactive 3D representation of the expanding uncertainty distribution across the simulation horizon.

### Streamlit Dashboard

Provides an interactive interface for:

* Ticker selection
* Date-range configuration
* Forecast-horizon selection
* Monte Carlo simulation controls
* Historical price visualization
* Chronos forecast intervals
* Hybrid volatility metrics
* VaR and CVaR reporting
* Monte Carlo path visualization
* Terminal-price distribution
* Interactive 3D risk surface

---

## System Architecture

```text
                    Historical OHLCV Data
                             |
                             v
                    Data Preprocessing
                             |
                             v
                      Amazon Chronos-T5
                             |
              +--------------+--------------+
              |                             |
              v                             v
       Median Forecast              Forecast Distribution
              |                             |
              v                             v
      AI Drift Estimate          AI-Implied Volatility
              |                             |
              |                  Historical Volatility
              |                             |
              |                             v
              |                    Hybrid Volatility
              |                             |
              +--------------+--------------+
                             |
                             v
                   GBM Monte Carlo Engine
                             |
                             v
                 1,000 × 252-Day Scenarios
                             |
          +------------------+------------------+
          |                  |                  |
          v                  v                  v
         VaR               CVaR             Drawdown
          |                  |                  |
          +------------------+------------------+
                             |
                             v
                    Risk Analytics Layer
                             |
          +------------------+------------------+
          |                                     |
          v                                     v
   3D Risk Surface                    Streamlit Dashboard
```

---

## Project Structure

```text
chronos-quant-risk-lab/
|
├── app/
│   └── streamlit_app.py
|
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── forecast.py
│   ├── backtest.py
│   ├── volatility.py
│   ├── monte_carlo.py
│   ├── risk_metrics.py
│   ├── risk_surface.py
│   └── visualization.py
|
├── notebooks/
│   └── 01_data_exploration.ipynb
|
├── data/
│   ├── raw/
│   └── processed/
|
├── outputs/
│   ├── plots/
│   └── reports/
|
├── main.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Module Responsibilities

| Module             | Responsibility                                                           |
| ------------------ | ------------------------------------------------------------------------ |
| `data_loader.py`   | Downloads historical market data and manages raw storage                 |
| `preprocess.py`    | Computes returns, log returns, moving averages, and rolling volatility   |
| `forecast.py`      | Loads Chronos-T5 and generates probabilistic forecasts                   |
| `backtest.py`      | Performs walk-forward evaluation and naive baseline comparison           |
| `volatility.py`    | Estimates historical, AI-implied, and hybrid volatility                  |
| `monte_carlo.py`   | Generates GBM-based simulated market paths                               |
| `risk_metrics.py`  | Computes VaR, CVaR, loss probability, terminal statistics, and drawdowns |
| `risk_surface.py`  | Builds percentile surfaces and uncertainty-cone visualizations           |
| `visualization.py` | Generates forecast and Monte Carlo plots                                 |
| `streamlit_app.py` | Provides the interactive analytics dashboard                             |

---

## Technology Stack

### Programming and Analytics

* Python
* NumPy
* Pandas
* scikit-learn

### AI and Forecasting

* Amazon Chronos-T5
* PyTorch
* Hugging Face Transformers

### Market Data

* yfinance

### Visualization

* Matplotlib
* Plotly

### Application Layer

* Streamlit

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/VenomX616/chronos-quant-risk-lab.git
cd chronos-quant-risk-lab
```

### 2. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The first Chronos execution may download pretrained model weights and can take longer than subsequent runs.

---

## Usage

### Run the complete quantitative pipeline

```bash
python main.py
```

The pipeline executes:

```text
1. Download market data
2. Preprocess historical prices
3. Generate Chronos-T5 forecast
4. Build prediction intervals
5. Estimate hybrid volatility
6. Run Monte Carlo simulation
7. Calculate VaR/CVaR and drawdown metrics
8. Generate 3D uncertainty surface
9. Run walk-forward backtest
10. Save plots and reports
```

### Run the Streamlit dashboard

```bash
streamlit run app/streamlit_app.py
```

Use the sidebar to configure:

* ticker,
* start and end dates,
* forecast horizon,
* number of Monte Carlo simulations,
* simulation horizon.

---

## Walk-Forward Backtesting Methodology

For each evaluation origin `T`:

```text
Historical observations available through T
                  |
                  v
          Chronos Forecast
                  |
                  v
        Predict T+1 ... T+h
                  |
                  v
      Compare against realized prices
                  |
                  v
          Advance origin forward
```

At no point should observations after the forecast origin be included in the forecasting context.

The framework compares Chronos against a naive persistence model to test whether the foundation model adds value beyond a simple last-price benchmark.

---

## Risk Methodology

### Historical Volatility

Historical volatility is estimated from recent log returns and annualized using approximately 252 trading days.

### AI-Implied Volatility

Chronos generates multiple forecast paths. The implementation derives return variation across those forecast trajectories and annualizes the resulting estimate.

### Hybrid Volatility

The two volatility signals are combined through configurable weights.

### Monte Carlo Drift

The median Chronos forecast is converted into a horizon log-return estimate and annualized before being used as the GBM drift input.

To reduce explosive long-horizon simulations, the current pipeline caps extreme annualized drift estimates.

### Value at Risk

VaR estimates a loss threshold associated with a selected tail probability under the simulated distribution.

### Conditional Value at Risk

CVaR, also called Expected Shortfall, estimates the average loss within outcomes beyond the VaR threshold.

---

## Generated Outputs

The pipeline can generate:

```text
outputs/
├── plots/
│   ├── AAPL_chronos_forecast.png
│   ├── AAPL_monte_carlo.png
│   ├── AAPL_3d_risk_surface.html
│   └── AAPL_uncertainty_cone.html
|
└── reports/
    ├── AAPL_volatility_report.csv
    ├── AAPL_monte_carlo_paths.csv
    ├── AAPL_risk_report.csv
    ├── AAPL_backtest_results.csv
    └── AAPL_backtest_summary.csv
```

Generated outputs may be excluded from version control depending on `.gitignore` configuration.

---

## Example Research Questions

The framework can be used to investigate questions such as:

* Does Chronos outperform a naive persistence forecast out of sample?
* How stable is directional accuracy across rolling evaluation windows?
* How does AI-implied uncertainty compare with recent realized volatility?
* How sensitive are VaR and CVaR estimates to volatility-blend weights?
* How quickly does the simulated uncertainty cone expand over time?
* How sensitive are terminal outcomes to drift caps and simulation assumptions?

---

## Limitations

This project has several important limitations:

1. **Stock prices are highly noisy and non-stationary.** Forecast accuracy does not imply persistent tradable alpha.

2. **Chronos is used as a pretrained forecasting model.** It is not fine-tuned on proprietary market microstructure or alternative datasets.

3. **GBM is a simplified market model.** It assumes continuous price dynamics and does not explicitly model jumps, volatility clustering, regime changes, or fat tails.

4. **Hybrid volatility weights are currently heuristic.** The default 70/30 blend is a modeling assumption rather than an out-of-sample optimized parameter.

5. **Forecast-derived drift is unstable.** Small differences in a short-horizon forecast can produce large annualized drift estimates.

6. **VaR is not a maximum-loss guarantee.** Losses can exceed the VaR threshold.

7. **Backtest results depend on horizon, evaluation window, model sampling, and market regime.**

8. **Transaction costs, slippage, liquidity, taxes, and execution constraints are not modeled.**

---

## Future Improvements

Planned extensions include:

* Out-of-sample calibration of volatility-blend weights
* Chronos-Bolt and newer foundation-model comparisons
* ARIMA, GARCH, and exponential-smoothing benchmarks
* Regime-aware volatility modeling
* Block bootstrap Monte Carlo simulation
* Jump-diffusion processes
* Student-t return innovations
* Multi-asset portfolio simulation
* Correlated Monte Carlo paths
* Portfolio-level VaR and CVaR
* Expected Shortfall backtesting
* Transaction-cost modeling
* Model monitoring and experiment tracking
* Cached backtest execution in the Streamlit dashboard
* Automated CI testing

---

## Why This Project Matters

Foundation models make sophisticated forecasting engines increasingly accessible, but forecasting alone is not a complete quantitative system.

The larger engineering challenge is building the surrounding framework:

```text
Forecasting
    +
Point-in-Time Validation
    +
Baseline Comparison
    +
Uncertainty Estimation
    +
Scenario Simulation
    +
Tail-Risk Analytics
```

This project demonstrates how a pretrained time-series foundation model can be integrated into a broader quantitative research workflow rather than treated as a standalone prediction tool.

---

## Author

**Ansh**

GitHub: `VenomX616`

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## Disclaimer

This repository is for educational, research, and portfolio demonstration purposes only.

Nothing in this project constitutes:

* financial advice,
* investment advice,
* a recommendation to buy or sell securities,
* a guarantee of forecast accuracy,
* a production-ready trading strategy.

Financial markets involve substantial risk, and simulated performance does not guarantee future results.
