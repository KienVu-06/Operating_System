import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from core.process import ProcessType

TYPE_ID = {ProcessType.CPU_BOUND: 0, ProcessType.IO_BOUND: 1, ProcessType.BALANCED: 2}


class QuantumPredictor:
    """
    Predicts remaining_burst when a process enters CPU.
    Trained on synthetic burst data — independent of baseline decisions.
    """

    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)

    def train(self, training_data):
        X = [d[0] for d in training_data]
        y = [d[1] for d in training_data]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_tr, y_tr)
        mae = mean_absolute_error(y_te, self.model.predict(X_te))
        print(f"  QuantumPredictor MAE : {mae:.2f} ticks")

    def predict(self, process) -> int:
        features = self._extract(process)
        return max(1, int(round(self.model.predict([features])[0])))

    def _extract(self, process):
        hist = process.burst_history if process.burst_history else [process.burst_time]
        return [
            float(np.mean(hist)),
            float(np.std(hist)) if len(hist) > 1 else 0.0,
            float(np.max(hist)),
            float(hist[-1]),
            float(process.preempt_count),
            float(process.remaining_burst),
            float(TYPE_ID.get(process.ptype, 0)),
        ]
