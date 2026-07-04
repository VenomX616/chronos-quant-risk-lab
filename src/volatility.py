import numpy as np
import pandas as pd


class HybridVolatilityEstimator:

    def __init__(
        self,
        historical_weight=0.7,
        ai_weight=0.3,
        trading_days=252
    ):
        if not np.isclose(
            historical_weight + ai_weight,
            1.0
        ):
            raise ValueError(
                "Historical and AI weights must sum to 1."
            )

        self.historical_weight = historical_weight
        self.ai_weight = ai_weight
        self.trading_days = trading_days

    def historical_volatility(
        self,
        price_series,
        window=30
    ):
        prices = np.asarray(
            price_series,
            dtype=float
        ).reshape(-1)

        if len(prices) < window + 1:
            raise ValueError(
                "Not enough price observations "
                "for historical volatility."
            )

        recent_prices = prices[
            -(window + 1):
        ]

        log_returns = np.diff(
            np.log(recent_prices)
        )

        daily_volatility = np.std(
            log_returns,
            ddof=1
        )

        annualized_volatility = (
            daily_volatility
            * np.sqrt(self.trading_days)
        )

        return float(
            annualized_volatility
        )

    def ai_implied_volatility(
        self,
        forecast
    ):
        forecast_np = (
            forecast
            .detach()
            .cpu()
            .numpy()
        )

        # Expected shape:
        # [batch, samples, horizon]
        if forecast_np.ndim == 3:
            forecast_np = forecast_np[0]

        if forecast_np.ndim != 2:
            raise ValueError(
                "Forecast must have shape "
                "[samples, horizon] or "
                "[batch, samples, horizon]."
            )

        # Remove invalid/non-positive paths
        valid_paths = forecast_np[
            np.all(
                np.isfinite(forecast_np),
                axis=1
            )
            &
            np.all(
                forecast_np > 0,
                axis=1
            )
        ]

        if len(valid_paths) == 0:
            raise ValueError(
                "No valid positive forecast paths "
                "available for AI volatility."
            )

        # Log returns within every forecast path
        log_returns = np.diff(
            np.log(valid_paths),
            axis=1
        )

        # Pool forecast-path daily returns
        daily_volatility = np.std(
            log_returns,
            ddof=1
        )

        annualized_volatility = (
            daily_volatility
            * np.sqrt(self.trading_days)
        )

        return float(
            annualized_volatility
        )

    def hybrid_volatility(
        self,
        historical_vol,
        ai_vol
    ):
        hybrid_vol = (
            self.historical_weight
            * historical_vol
            +
            self.ai_weight
            * ai_vol
        )

        return float(hybrid_vol)

    def estimate(
        self,
        price_series,
        forecast,
        historical_window=30
    ):
        historical_vol = (
            self.historical_volatility(
                price_series,
                window=historical_window
            )
        )

        ai_vol = (
            self.ai_implied_volatility(
                forecast
            )
        )

        hybrid_vol = (
            self.hybrid_volatility(
                historical_vol,
                ai_vol
            )
        )

        return {
            "historical_volatility": (
                historical_vol
            ),
            "ai_implied_volatility": (
                ai_vol
            ),
            "hybrid_volatility": (
                hybrid_vol
            )
        }