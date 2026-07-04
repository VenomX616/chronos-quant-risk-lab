from pathlib import Path
import pandas as pd

from src.data_loader import StockDataLoader
from src.preprocess import DataPreprocessor
from src.forecast import ChronosForecaster
from src.visualization import ForecastVisualizer
from src.backtest import WalkForwardBacktester
from src.volatility import HybridVolatilityEstimator
from src.monte_carlo import MonteCarloSimulator
from src.risk_metrics import RiskAnalyzer
from src.risk_surface import RiskSurfaceVisualizer


TICKER = "AAPL"
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"

PREDICTION_LENGTH = 30

BACKTEST_HORIZON = 5
BACKTEST_WINDOWS = 10


def main():

    # -------------------------
    # Output directories
    # -------------------------

    reports_dir = Path("outputs/reports")
    plots_dir = Path("outputs/plots")

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plots_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------
    # 1. Load data
    # -------------------------

    loader = StockDataLoader()

    df = loader.download_data(
        ticker=TICKER,
        start_date=START_DATE,
        end_date=END_DATE
    )

    # -------------------------
    # 2. Preprocess
    # -------------------------

    processor = DataPreprocessor()

    processed = processor.preprocess(df)

    print("\nProcessed Data:")
    print(processed.head())

    # -------------------------
    # 3. Load Chronos
    # -------------------------

    forecaster = ChronosForecaster()

    # -------------------------
    # 4. Generate 30-day forecast
    # -------------------------

    forecast = forecaster.forecast(
        processed["Close"],
        prediction_length=PREDICTION_LENGTH
    )

    median, lower, upper = (
        forecaster.summarize_forecast(
            forecast
        )
    )

    print(
        "\nForecast shape:",
        forecast.shape
    )

    # -------------------------
    # 5. Visualize forecast
    # -------------------------

    visualizer = ForecastVisualizer()

    visualizer.plot_forecast(
        historical_series=processed["Close"],
        median_forecast=median,
        lower_bound=lower,
        upper_bound=upper,
        ticker=TICKER,
        prediction_length=PREDICTION_LENGTH
    )

    # -------------------------
    # 6. Hybrid volatility
    # -------------------------

    print(
        "\nEstimating hybrid volatility..."
    )

    volatility_estimator = (
        HybridVolatilityEstimator(
            historical_weight=0.7,
            ai_weight=0.3
        )
    )

    volatility_results = (
        volatility_estimator.estimate(
            price_series=processed["Close"],
            forecast=forecast,
            historical_window=30
        )
    )

    print("\nVolatility Estimates:")

    print(
        "Historical Volatility:",
        f"{volatility_results['historical_volatility']:.2%}"
    )

    print(
        "AI-Implied Volatility:",
        f"{volatility_results['ai_implied_volatility']:.2%}"
    )

    print(
        "Hybrid Volatility:",
        f"{volatility_results['hybrid_volatility']:.2%}"
    )
    volatility_report = pd.DataFrame(
        [
            {
                "ticker": TICKER,
                **volatility_results
            }
        ]
    )

    volatility_report.to_csv(
        "outputs/reports/"
        f"{TICKER}_volatility_report.csv",
        index=False
    )

    # -------------------------
    # 8. Monte Carlo simulation
    # -------------------------

    print(
        "\nRunning Monte Carlo simulation..."
    )

    monte_carlo = MonteCarloSimulator(
        num_simulations=1000,
        simulation_days=252,
        trading_days=252,
        random_seed=42
    )

    current_price = float(
        processed["Close"].iloc[-1]
    )

    ai_drift = (
        monte_carlo.estimate_ai_drift(
            current_price=current_price,
            median_forecast=median
        )
    )

    # Cap extreme annualized drift
    # to reduce explosive simulations
    ai_drift = max(
        min(ai_drift, 0.50),
        -0.50
    )

    hybrid_volatility = (
        volatility_results[
            "hybrid_volatility"
        ]
    )

    simulation_paths = (
        monte_carlo.simulate(
            current_price=current_price,
            annualized_drift=ai_drift,
            annualized_volatility=(
                hybrid_volatility
            )
        )
    )

    print(
        "Current Price:",
        f"${current_price:.2f}"
    )

    print(
        "AI Annualized Drift:",
        f"{ai_drift:.2%}"
    )

    print(
        "Hybrid Volatility:",
        f"{hybrid_volatility:.2%}"
    )

    print(
        "Simulation Shape:",
        simulation_paths.shape
    )
    visualizer.plot_monte_carlo(
        simulation_paths=simulation_paths,
        ticker=TICKER,
        max_paths=100
    )

    # -------------------------
    # 9. Save Monte Carlo paths
    # -------------------------

    simulation_df = pd.DataFrame(
        simulation_paths
    )

    simulation_df.index.name = (
        "trading_day"
    )

    simulation_path = (
        reports_dir
        / f"{TICKER}_monte_carlo_paths.csv"
    )

    simulation_df.to_csv(
        simulation_path
    )

    print(
        f"\nMonte Carlo paths saved to "
        f"{simulation_path}"
    )

    # -------------------------
    # 11. Risk analytics
    # -------------------------

    print(
        "\nCalculating risk metrics..."
    )

    risk_analyzer = RiskAnalyzer()

    risk_results = risk_analyzer.analyze(
        simulation_paths
    )

    print("\nRisk Analytics:")

    print(
        "95% VaR:",
        f"{risk_results['var_95']:.2%}"
    )

    print(
        "99% VaR:",
        f"{risk_results['var_99']:.2%}"
    )

    print(
        "95% CVaR:",
        f"{risk_results['cvar_95']:.2%}"
    )

    print(
        "99% CVaR:",
        f"{risk_results['cvar_99']:.2%}"
    )

    print(
        "Probability of Loss:",
        f"{risk_results['probability_of_loss']:.2%}"
    )

    print(
        "Expected Terminal Price:",
        f"${risk_results['expected_terminal_price']:.2f}"
    )

    print(
        "Median Terminal Price:",
        f"${risk_results['median_terminal_price']:.2f}"
    )

    print(
        "5th Percentile Price:",
        f"${risk_results['terminal_price_5th_percentile']:.2f}"
    )

    print(
        "95th Percentile Price:",
        f"${risk_results['terminal_price_95th_percentile']:.2f}"
    )

    print(
        "Worst Simulated Drawdown:",
        f"{risk_results['worst_simulated_drawdown']:.2%}"
    )

    print(
        "Average Max Drawdown:",
        f"{risk_results['average_max_drawdown']:.2%}"
    )

    # -------------------------
    # 12. Save risk report
    # -------------------------

    risk_report = pd.DataFrame(
        [
            {
                "ticker": TICKER,
                "current_price": current_price,
                "ai_annualized_drift": ai_drift,
                "hybrid_volatility": (
                    hybrid_volatility
                ),
                **risk_results
            }
        ]
    )

    risk_path = (
        reports_dir
        / f"{TICKER}_risk_report.csv"
    )

    risk_report.to_csv(
        risk_path,
        index=False
    )

    print(
        f"\nRisk report saved to "
        f"{risk_path}"
    )

    # -------------------------
    # 13. 3D risk surface
    # -------------------------

    print(
        "\nGenerating 3D risk surface..."
    )

    risk_surface_visualizer = (
        RiskSurfaceVisualizer(
            output_dir="outputs/plots"
        )
    )

    risk_surface_figure = (
        risk_surface_visualizer.plot_surface(
            simulation_paths=simulation_paths,
            ticker=TICKER,
            percentiles=[
                1,
                5,
                10,
                20,
                30,
                40,
                50,
                60,
                70,
                80,
                90,
                95,
                99
            ]
        )
    )

    # -------------------------
    # 7. Walk-forward backtest
    # -------------------------

    print(
        "\nStarting walk-forward backtest..."
    )

    backtester = WalkForwardBacktester(
        forecaster=forecaster,
        forecast_horizon=BACKTEST_HORIZON,
        evaluation_windows=BACKTEST_WINDOWS,
        step_size=1
    )

    backtest_results = backtester.run(
        processed["Close"]
    )

    # -------------------------
    # 8. Backtest summary
    # -------------------------

    summary = backtester.summarize(
        backtest_results
    )

    print("\nBacktest Summary:")
    print(summary)

    # -------------------------
    # 9. Save results
    # -------------------------

    output_dir = Path(
        "outputs/reports"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = (
        output_dir
        / f"{TICKER}_backtest_results.csv"
    )

    summary_path = (
        output_dir
        / f"{TICKER}_backtest_summary.csv"
    )

    backtest_results.to_csv(
        results_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        header=True
    )

    print(
        f"\nBacktest results saved to "
        f"{results_path}"
    )

    print(
        f"Backtest summary saved to "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()