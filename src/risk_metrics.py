import numpy as np


class RiskAnalyzer:

    def __init__(self):
        pass

    @staticmethod
    def terminal_returns(
        simulation_paths
    ):
        paths = np.asarray(
            simulation_paths,
            dtype=float
        )

        if paths.ndim != 2:
            raise ValueError(
                "simulation_paths must be "
                "a 2D array."
            )

        initial_price = paths[0, 0]

        terminal_prices = paths[-1]

        returns = (
            terminal_prices
            / initial_price
            - 1
        )

        return returns

    def value_at_risk(
        self,
        simulation_paths,
        confidence_level=0.95
    ):
        returns = self.terminal_returns(
            simulation_paths
        )

        tail_probability = (
            1 - confidence_level
        )

        return_quantile = np.quantile(
            returns,
            tail_probability
        )

        var = max(
            0.0,
            -return_quantile
        )

        return float(var)

    def conditional_value_at_risk(
        self,
        simulation_paths,
        confidence_level=0.95
    ):
        returns = self.terminal_returns(
            simulation_paths
        )

        tail_probability = (
            1 - confidence_level
        )

        return_quantile = np.quantile(
            returns,
            tail_probability
        )

        tail_returns = returns[
            returns <= return_quantile
        ]

        if len(tail_returns) == 0:
            return 0.0

        cvar = max(
            0.0,
            -np.mean(tail_returns)
        )

        return float(cvar)

    def probability_of_loss(
        self,
        simulation_paths
    ):
        returns = self.terminal_returns(
            simulation_paths
        )

        probability = np.mean(
            returns < 0
        )

        return float(probability)

    @staticmethod
    def terminal_price_statistics(
        simulation_paths
    ):
        paths = np.asarray(
            simulation_paths,
            dtype=float
        )

        terminal_prices = paths[-1]

        statistics = {
            "expected_terminal_price": float(
                np.mean(terminal_prices)
            ),
            "median_terminal_price": float(
                np.median(terminal_prices)
            ),
            "terminal_price_std": float(
                np.std(
                    terminal_prices,
                    ddof=1
                )
            ),
            "terminal_price_5th_percentile": float(
                np.quantile(
                    terminal_prices,
                    0.05
                )
            ),
            "terminal_price_95th_percentile": float(
                np.quantile(
                    terminal_prices,
                    0.95
                )
            )
        }

        return statistics

    @staticmethod
    def maximum_drawdown(
        simulation_paths
    ):
        paths = np.asarray(
            simulation_paths,
            dtype=float
        )

        running_max = np.maximum.accumulate(
            paths,
            axis=0
        )

        drawdowns = (
            paths
            / running_max
            - 1
        )

        path_max_drawdowns = np.min(
            drawdowns,
            axis=0
        )

        worst_drawdown = np.min(
            path_max_drawdowns
        )

        average_max_drawdown = np.mean(
            path_max_drawdowns
        )

        median_max_drawdown = np.median(
            path_max_drawdowns
        )

        return {
            "worst_simulated_drawdown": float(
                abs(worst_drawdown)
            ),
            "average_max_drawdown": float(
                abs(average_max_drawdown)
            ),
            "median_max_drawdown": float(
                abs(median_max_drawdown)
            )
        }

    def analyze(
        self,
        simulation_paths
    ):
        var_95 = self.value_at_risk(
            simulation_paths,
            confidence_level=0.95
        )

        var_99 = self.value_at_risk(
            simulation_paths,
            confidence_level=0.99
        )

        cvar_95 = (
            self.conditional_value_at_risk(
                simulation_paths,
                confidence_level=0.95
            )
        )

        cvar_99 = (
            self.conditional_value_at_risk(
                simulation_paths,
                confidence_level=0.99
            )
        )

        probability_loss = (
            self.probability_of_loss(
                simulation_paths
            )
        )

        terminal_stats = (
            self.terminal_price_statistics(
                simulation_paths
            )
        )

        drawdown_stats = (
            self.maximum_drawdown(
                simulation_paths
            )
        )

        return {
            "var_95": var_95,
            "var_99": var_99,
            "cvar_95": cvar_95,
            "cvar_99": cvar_99,
            "probability_of_loss": (
                probability_loss
            ),
            **terminal_stats,
            **drawdown_stats
        }