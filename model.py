from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler


class OnlinePM25Predictor:
    def __init__(self, learning_rate: float = 0.03) -> None:
        self.scaler = StandardScaler()
        self.regressor = SGDRegressor(
            loss="squared_error",
            learning_rate="constant",
            eta0=learning_rate,
            penalty="l2",
            alpha=1e-4,
            random_state=42,
        )
        self.is_initialized = False
        self.updates_count = 0

    @staticmethod
    def _features_from_row(row: Dict[str, object], lag_pm25: float) -> np.ndarray:
        return np.array(
            [[
                float(row["temp_c"]),
                float(row["humidity"]),
                float(row["wind_kmh"]),
                float(lag_pm25),
            ]],
            dtype=np.float64,
        )

    def fit_initial_batch(self, df: pd.DataFrame) -> None:
        if df.empty or len(df) < 2:
            return
        vals = df["actual_pm2_5"].to_numpy(dtype=np.float64)
        lags = np.concatenate([[vals[0]], vals[:-1]])
        X = np.column_stack(
            [
                df["temp_c"].to_numpy(dtype=np.float64),
                df["humidity"].to_numpy(dtype=np.float64),
                df["wind_kmh"].to_numpy(dtype=np.float64),
                lags,
            ]
        )
        y = vals

        self.scaler.partial_fit(X)
        X_scaled = self.scaler.transform(X)
        self.regressor.partial_fit(X_scaled, y)
        self.is_initialized = True
        self.updates_count += len(y)

    def predict_next(self, row: Dict[str, object], lag_pm25: float) -> float:
        X = self._features_from_row(row, lag_pm25)
        if not self.is_initialized:
            return round(float(row["actual_pm2_5"]), 2)
        X_scaled = self.scaler.transform(X)
        pred = float(self.regressor.predict(X_scaled)[0])
        return round(max(0.5, pred), 2)

    def update_online(self, row: Dict[str, object], lag_pm25: float, actual_y: float) -> None:
        X = self._features_from_row(row, lag_pm25)
        y = np.array([float(actual_y)], dtype=np.float64)
        self.scaler.partial_fit(X)
        X_scaled = self.scaler.transform(X)
        self.regressor.partial_fit(X_scaled, y)
        self.is_initialized = True
        self.updates_count += 1

    def set_learning_rate(self, lr: float) -> None:
        self.regressor.eta0 = float(lr)

    @staticmethod
    def compute_rolling_mae(recent_errors: List[float]) -> float:
        if not recent_errors:
            return 0.0
        return round(float(np.mean(recent_errors)), 3)
