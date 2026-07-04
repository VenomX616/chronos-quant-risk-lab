import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


class ForecastVisualizer:

    def __init__(self, output_dir="outputs/plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_monte_carlo(
        self,
        simulation_paths,
        ticker,
        max_paths=100
    ):
        plt.figure(
            figsize=(14, 7)
        )

        paths_to_plot = min(
            max_paths,
            simulation_paths.shape[1]
        )

        for simulation in range(
            paths_to_plot
        ):
            plt.plot(
                simulation_paths[
                    :,
                    simulation
                ],
                alpha=0.15,
                linewidth=0.8
            )

        plt.title(
            f"{ticker} Monte Carlo "
            f"Price Simulation"
        )

        plt.xlabel(
            "Trading Day"
        )

        plt.ylabel(
            "Simulated Price"
        )

        plt.grid(
            alpha=0.3
        )

        plt.tight_layout()

        output_path = (
            self.output_dir
            / f"{ticker}_monte_carlo.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        print(
            f"Monte Carlo plot saved to "
            f"{output_path}"
        )

        plt.show()

    def plot_forecast(
        self,
        historical_series,
        median_forecast,
        lower_bound,
        upper_bound,
        ticker,
        prediction_length=30,
        history_window=180
    ):
        # Keep only recent history for readability
        history = historical_series.tail(history_window)

        # Generate future business-day dates
        last_date = history.index[-1]

        future_dates = pd.bdate_range(
            start=last_date + pd.Timedelta(days=1),
            periods=prediction_length
        )

        # Create figure
        plt.figure(figsize=(14, 6))

        # Historical prices
        plt.plot(
            history.index,
            history.values,
            label="Historical Price",
            linewidth=2
        )

        # Median forecast
        plt.plot(
            future_dates,
            median_forecast,
            label="Chronos Median Forecast",
            linewidth=2
        )

        # Prediction interval
        plt.fill_between(
            future_dates,
            lower_bound,
            upper_bound,
            alpha=0.25,
            label="80% Prediction Interval"
        )

        plt.title(
            f"{ticker} Stock Price Forecast using Chronos-T5"
        )

        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        # Save plot
        output_path = (
            self.output_dir /
            f"{ticker}_chronos_forecast.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Forecast plot saved to {output_path}")

        plt.show()