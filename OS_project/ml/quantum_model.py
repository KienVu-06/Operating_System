import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from core.process import ProcessType

TYPE_ID = {ProcessType.CPU_BOUND: 0, ProcessType.IO_BOUND: 1, ProcessType.BALANCED: 2}

# Phải khớp với FINISH_THRESHOLD trong generator.py
FINISH_THRESHOLD = 14
EXTENDED_QUANTUM = 14   # quantum khi AI predict process sắp xong


class QuantumPredictor:
    """
    THAY ĐỔI SO VỚI TRƯỚC:
      Cũ: RandomForestRegressor predict remaining_burst
          → trivial vì remaining_burst là feature trực tiếp (MAE=0)

      Mới: RandomForestClassifier predict "sắp xong chưa?"
          Label 1 = remaining <= 14 tick → tăng quantum để xong luôn
          Label 0 = remaining > 14 tick  → giữ quantum=10 như bình thường
          Features: burst_history stats + preempt_count + type
                    KHÔNG có remaining_burst
          → AI thực sự học từ pattern lịch sử và loại process
    """

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",   # handle imbalance: label=1 ít hơn label=0
            random_state=42
        )

    def train(self, training_data):
        X = [d[0] for d in training_data]
        y = [d[1] for d in training_data]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
        self.model.fit(X_tr, y_tr)

        y_pred = self.model.predict(X_te)
        acc    = accuracy_score(y_te, y_pred)
        print(f"  QuantumPredictor Accuracy : {acc:.2%}")
        print(f"  (label=1: process finishing soon, label=0: process has long burst left)")

    def predict_finishing_soon(self, process) -> bool:
        """Returns True if AI predicts process will finish within next quantum+buffer."""
        features = self._extract(process)
        return bool(self.model.predict([features])[0])

    def decide_quantum(self, process) -> int:
        """
        Main decision:
          finishing soon → extend quantum so process completes without preemption
          not finishing  → use fixed quantum=10 (fair Round Robin)
        """
        if self.predict_finishing_soon(process):
            # Give enough room to finish — cap at remaining_burst if known
            return EXTENDED_QUANTUM
        return 10

    def _extract(self, process):
        hist = process.burst_history   # list of actual burst durations so far
        return [
            float(np.mean(hist))                    if hist else 0.0,
            float(np.std(hist)) if len(hist) > 1    else 0.0,
            float(np.max(hist))                     if hist else 0.0,
            float(hist[-1])                         if hist else 0.0,
            float(process.preempt_count),
            float(TYPE_ID.get(process.ptype, 0)),
            # remaining_burst intentionally excluded — not available in real OS
        ]
