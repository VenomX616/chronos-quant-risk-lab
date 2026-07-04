from chronos import ChronosPipeline
import torch
import numpy as np


class ChronosForecaster:

    def __init__(
        self,
        model_name="amazon/chronos-t5-base",
        device="cpu"
    ):
        print("Loading Chronos model...")

        self.pipeline = ChronosPipeline.from_pretrained(
            model_name,
            device_map=device,
            torch_dtype=torch.float32
        )

        print("Model loaded successfully!")

    def forecast(
        self,
        series,
        prediction_length=30
    ):
        # Convert pandas Series / array to clean 1D NumPy array
        series_np = np.asarray(series, dtype=np.float32).reshape(-1)

        # Convert to tensor
        context = torch.tensor(
            series_np,
            dtype=torch.float32
        )

        # IMPORTANT:
        # Pass context positionally, not context=context
        forecast = self.pipeline.predict(
            context,
            prediction_length=prediction_length
        )

        return forecast

    def summarize_forecast(self, forecast):
        forecast_np = forecast.detach().cpu().numpy()[0]

        median = np.median(forecast_np, axis=0)
        lower = np.quantile(forecast_np, 0.1, axis=0)
        upper = np.quantile(forecast_np, 0.9, axis=0)

        return median, lower, upper