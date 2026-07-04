from pathlib import Path
from datetime import datetime
import pandas as pd
import yfinance as yf


class StockDataLoader:
    """
    Downloads and stores historical stock market data.
    """

    def __init__(self, data_dir="data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:

        print(f"Downloading {ticker}...")

        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            group_by="column"
        )

        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty:
            raise ValueError(f"No data found for {ticker}")

        csv_path = self.data_dir / f"{ticker}.csv"

        df.to_csv(csv_path)

        print(f"Saved to {csv_path}")

        return df