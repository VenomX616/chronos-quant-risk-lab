import numpy as np
import pandas as pd


class DataPreprocessor:

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        # Daily Return
        df["Return"] = df["Close"].pct_change()

        # Log Return
        df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

        # Moving Averages
        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA50"] = df["Close"].rolling(50).mean()

        # Rolling Volatility
        df["Volatility"] = (
            df["Log_Return"]
            .rolling(20)
            .std()
            * np.sqrt(252)
        )

        df.dropna(inplace=True)

        return df