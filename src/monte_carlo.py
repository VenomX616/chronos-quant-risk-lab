import numpy as np


class MonteCarloSimulator:

    def __init__(
        self,
        num_simulations=1000,
        simulation_days=252,
        trading_days=252,
        random_seed=42
    ):
        self.num_simulations = num_simulations
        self.simulation_days = simulation_days
        self.trading_days = trading_days
        self.random_seed = random_seed

    def estimate_ai_drift(
        self,
        current_price,
        median_forecast
    ):
        median_forecast = np.asarray(
            median_forecast,
            dtype=float
        ).reshape(-1)

        if current_price <= 0:
            raise ValueError(
                "Current price must be positive."
            )

        if len(median_forecast) == 0:
            raise ValueError(
                "Median forecast is empty."
            )

        final_forecast_price = float(
            median_forecast[-1]
        )

        if final_forecast_price <= 0:
            raise ValueError(
                "Final forecast price must be positive."
            )

        forecast_horizon = len(
            median_forecast
        )

        horizon_log_return = np.log(
            final_forecast_price
            / current_price
        )

        annualized_drift = (
            horizon_log_return
            * self.trading_days
            / forecast_horizon
        )

        return float(annualized_drift)

    def simulate(
        self,
        current_price,
        annualized_drift,
        annualized_volatility
    ):
        if current_price <= 0:
            raise ValueError(
                "Current price must be positive."
            )

        if annualized_volatility < 0:
            raise ValueError(
                "Volatility cannot be negative."
            )

        rng = np.random.default_rng(
            self.random_seed
        )

        dt = 1 / self.trading_days

        paths = np.zeros(
            (
                self.simulation_days + 1,
                self.num_simulations
            ),
            dtype=float
        )

        paths[0] = current_price

        random_shocks = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(
                self.simulation_days,
                self.num_simulations
            )
        )

        drift_component = (
            annualized_drift
            - 0.5
            * annualized_volatility ** 2
        ) * dt

        diffusion_component = (
            annualized_volatility
            * np.sqrt(dt)
            * random_shocks
        )

        for day in range(
            1,
            self.simulation_days + 1
        ):
            paths[day] = (
                paths[day - 1]
                * np.exp(
                    drift_component
                    + diffusion_component[
                        day - 1
                    ]
                )
            )

        return paths