import json
import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class TabularRiskPredictor:
    def __init__(self):
        self.model_path = "app/xgb_supply_model.json"
        self.scaler_path = "app/scaler_params.json"
        self.scaler = StandardScaler()
        self.model = None
        self.feature_cols = [
            "lead_time_days",
            "historical_delay_rate",
            "order_value",
            "port_congestion_index",
            "supplier_credit_score",
        ]
        self._train_or_load_model()

    def _save_scaler(self):
        payload = {
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
        }
        with open(self.scaler_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def _load_scaler(self) -> bool:
        if not os.path.exists(self.scaler_path):
            return False
        try:
            with open(self.scaler_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.scaler.mean_ = pd.Series(payload["mean"]).to_numpy()
            self.scaler.scale_ = pd.Series(payload["scale"]).to_numpy()
            self.scaler.var_ = self.scaler.scale_**2
            self.scaler.n_features_in_ = len(payload["mean"])
            return True
        except Exception:
            return False

    def _train_or_load_model(self):
        data_path = "data/supply_chain_data.csv"
        has_scaler = self._load_scaler()

        if os.path.exists(self.model_path) and has_scaler:
            self.model = xgb.XGBClassifier()
            self.model.load_model(self.model_path)
            return

        if not os.path.exists(data_path):
            return

        df = pd.read_csv(data_path)
        X = df.drop("delayed_target", axis=1)
        y = df["delayed_target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        self._save_scaler()

        self.model = xgb.XGBClassifier(
            n_estimators=50, max_depth=4, learning_rate=0.1, random_state=42
        )
        self.model.fit(X_train_scaled, y_train)
        self.model.save_model(self.model_path)

    def predict_delay_risk(
        self,
        lead_time: float,
        delay_rate: float,
        order_value: float,
        congestion: float,
        credit_score: float,
    ) -> float:
        """Predicts shipment delay probability using trained XGBoost model."""
        if self.model is None:
            return 0.65

        input_df = pd.DataFrame(
            [[lead_time, delay_rate, order_value, congestion, credit_score]],
            columns=self.feature_cols,
        )

        if hasattr(self.scaler, "mean_"):
            scaled_input = self.scaler.transform(input_df)
        else:
            scaled_input = input_df.to_numpy()

        probabilities = self.model.predict_proba(scaled_input)
        return float(probabilities[0][1])