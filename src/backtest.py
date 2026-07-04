import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


class WalkForwardBacktester:

    def __init__(
        self,
        forecaster,
        forecast_horizon=5,
        evaluation_windows=90,
        step_size=1
    ):
        self.forecaster = forecaster
        self.forecast_horizon = forecast_horizon
        self.evaluation_windows = evaluation_windows
        self.step_size = step_size

    @staticmethod
    def _safe_mape(actual, predicted):
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)

        mask = actual != 0

        if not np.any(mask):
            return np.nan

        return (
            np.mean(
                np.abs(
                    (actual[mask] - predicted[mask])
                    / actual[mask]
                )
            )
            * 100
        )

    @staticmethod
    def _directional_accuracy(
        last_observed_price,
        actual,
        predicted
    ):
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)

        actual_path = np.concatenate(
            [[last_observed_price], actual]
        )

        predicted_path = np.concatenate(
            [[last_observed_price], predicted]
        )

        actual_direction = np.sign(
            np.diff(actual_path)
        )

        predicted_direction = np.sign(
            np.diff(predicted_path)
        )

        return (
            np.mean(
                actual_direction
                == predicted_direction
            )
            * 100
        )

    def run(self, series):
        if not isinstance(series, pd.Series):
            series = pd.Series(series)

        series = (
            series
            .dropna()
            .astype(float)
        )

        required_points = (
            self.evaluation_windows
            + self.forecast_horizon
        )

        if len(series) < required_points:
            raise ValueError(
                "Not enough observations for backtesting."
            )

        results = []

        final_origin = (
            len(series)
            - self.forecast_horizon
        )

        first_origin = max(
            1,
            final_origin
            - (
                self.evaluation_windows
                * self.step_size
            )
        )

        origins = list(
            range(
                first_origin,
                final_origin,
                self.step_size
            )
        )

        origins = origins[
            -self.evaluation_windows:
        ]

        total_windows = len(origins)

        for window_number, origin in enumerate(
            origins,
            start=1
        ):
            print(
                f"Backtest window "
                f"{window_number}/{total_windows}"
            )

            # Data available only up to origin
            history = series.iloc[:origin]

            # Actual future prices
            actual = (
                series
                .iloc[
                    origin:
                    origin + self.forecast_horizon
                ]
                .to_numpy()
                .reshape(-1)
            )

            last_observed_price = float(
                history.iloc[-1]
            )

            # Chronos forecast
            forecast_samples = (
                self.forecaster.forecast(
                    history,
                    prediction_length=(
                        self.forecast_horizon
                    )
                )
            )

            median, lower, upper = (
                self.forecaster
                .summarize_forecast(
                    forecast_samples
                )
            )

            median = np.asarray(
                median,
                dtype=float
            ).reshape(-1)

            lower = np.asarray(
                lower,
                dtype=float
            ).reshape(-1)

            upper = np.asarray(
                upper,
                dtype=float
            ).reshape(-1)

            # Naive persistence baseline
            naive_prediction = np.full(
                self.forecast_horizon,
                last_observed_price,
                dtype=float
            )

            # -------------------------
            # Chronos metrics
            # -------------------------

            chronos_mae = mean_absolute_error(
                actual,
                median
            )

            chronos_rmse = np.sqrt(
                mean_squared_error(
                    actual,
                    median
                )
            )

            chronos_mape = self._safe_mape(
                actual,
                median
            )

            directional_accuracy = (
                self._directional_accuracy(
                    last_observed_price,
                    actual,
                    median
                )
            )

            # -------------------------
            # Naive baseline metrics
            # -------------------------

            naive_mae = mean_absolute_error(
                actual,
                naive_prediction
            )

            naive_rmse = np.sqrt(
                mean_squared_error(
                    actual,
                    naive_prediction
                )
            )

            naive_mape = self._safe_mape(
                actual,
                naive_prediction
            )

            # -------------------------
            # Interval coverage
            # -------------------------

            interval_coverage = (
                np.mean(
                    (actual >= lower)
                    & (actual <= upper)
                )
                * 100
            )

            results.append({
                "window": window_number,
                "origin_date": history.index[-1],
                "last_observed_price": (
                    last_observed_price
                ),
                "chronos_mae": chronos_mae,
                "chronos_rmse": chronos_rmse,
                "chronos_mape": chronos_mape,
                "directional_accuracy": (
                    directional_accuracy
                ),
                "interval_coverage": (
                    interval_coverage
                ),
                "naive_mae": naive_mae,
                "naive_rmse": naive_rmse,
                "naive_mape": naive_mape
            })

        return pd.DataFrame(results)

    def summarize(self, results):
        if results.empty:
            raise ValueError(
                "Backtest results are empty."
            )

        chronos_mae = (
            results["chronos_mae"].mean()
        )

        chronos_rmse = (
            results["chronos_rmse"].mean()
        )

        chronos_mape = (
            results["chronos_mape"].mean()
        )

        directional_accuracy = (
            results[
                "directional_accuracy"
            ].mean()
        )

        interval_coverage = (
            results[
                "interval_coverage"
            ].mean()
        )

        naive_mae = (
            results["naive_mae"].mean()
        )

        naive_rmse = (
            results["naive_rmse"].mean()
        )

        naive_mape = (
            results["naive_mape"].mean()
        )

        if naive_rmse != 0:
            rmse_improvement = (
                (
                    naive_rmse
                    - chronos_rmse
                )
                / naive_rmse
                * 100
            )
        else:
            rmse_improvement = np.nan

        summary = {
            "Chronos MAE": chronos_mae,
            "Chronos RMSE": chronos_rmse,
            "Chronos MAPE (%)": chronos_mape,
            "Directional Accuracy (%)": (
                directional_accuracy
            ),
            "Interval Coverage (%)": (
                interval_coverage
            ),
            "Naive MAE": naive_mae,
            "Naive RMSE": naive_rmse,
            "Naive MAPE (%)": naive_mape,
            "RMSE Improvement vs Naive (%)": (
                rmse_improvement
            )
        }

        return pd.Series(
            summary,
            name="Backtest Summary"
        )