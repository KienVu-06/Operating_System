"""
train_quantum_model.py — Train offline WorkloadClassifier và lưu vào file.

Chạy script này một lần trước khi chạy main.py:
    python train_quantum_model.py

Output:
    models/quantum_model.pkl   — RandomForest WorkloadClassifier đã train
"""

import os
import pickle

from data.generator   import generate_training_data
from ml.quantum_model import QuantumPredictor

MODEL_PATH = "models/quantum_model.pkl"


def train_quantum_model():
    os.makedirs("models", exist_ok=True)

    print(">>> Generating workload training data (1000 processes)...")
    data = generate_training_data(n_processes=1000, seed=7)
    print(f"    Total training samples : {len(data)}")

    print(">>> Training WorkloadClassifier (RandomForest)...")
    model = QuantumPredictor()
    model.train(data)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\n[Saved] WorkloadClassifier -> {MODEL_PATH}")
    return model


def load_quantum_model() -> QuantumPredictor:
    """Load model đã train từ file. Train mới nếu chưa có."""
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        print(f"  WorkloadClassifier   : Loaded from {MODEL_PATH}")
        return model
    else:
        print("  [INFO] quantum_model.pkl not found — training now...")
        return train_quantum_model()


if __name__ == "__main__":
    train_quantum_model()
