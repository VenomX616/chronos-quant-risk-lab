import numpy as np
import plotly.graph_objects as go
from pathlib import Path


class RiskSurfaceVisualizer:

    def __init__(
        self,
        output_dir="outputs/plots"
    ):
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    @staticmethod
    def calculate_percentile_surface(
        simulation_paths,
        percentiles=None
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

        if percentiles is None:
            percentiles = np.arange(
                5,
                100,
                5
            )

        percentiles = np.asarray(
            percentiles,
            dtype=float
        )

        surface = np.percentile(
            paths,
            percentiles,
            axis=1
        )

        return percentiles, surface

    def plot_surface(
        self,
        simulation_paths,
        ticker,
        percentiles=None
    ):
        percentiles, surface = (
            self.calculate_percentile_surface(
                simulation_paths,
                percentiles
            )
        )

        trading_days = np.arange(
            simulation_paths.shape[0]
        )

        x_grid, y_grid = np.meshgrid(
            trading_days,
            percentiles
        )

        figure = go.Figure(
            data=[
                go.Surface(
                    x=x_grid,
                    y=y_grid,
                    z=surface,
                    colorbar=dict(
                        title="Price"
                    )
                )
            ]
        )

        figure.update_layout(
            title=(
                f"{ticker} 3D Monte Carlo "
                f"Risk Surface"
            ),
            scene=dict(
                xaxis_title="Trading Day",
                yaxis_title="Percentile",
                zaxis_title="Simulated Price"
            ),
            width=1100,
            height=750
        )

        output_path = (
            self.output_dir
            / f"{ticker}_3d_risk_surface.html"
        )

        figure.write_html(
            str(output_path)
        )

        print(
            f"3D risk surface saved to "
            f"{output_path}"
        )

        figure.show()

        return figure