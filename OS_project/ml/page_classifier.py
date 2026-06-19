import torch
import torch.nn as nn
import os

CONFIDENCE_THRESHOLD = 0.92  # AI must be very confident before overriding LRU

class FeaturePageModel(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=128):
        super(FeaturePageModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
            # No Sigmoid here — BCEWithLogitsLoss handles it during training.
            # We apply sigmoid manually in predict_proba for inference.
        )

    def forward(self, x):
        return self.net(x)

class PageFeaturePredictor:
    def __init__(self, input_dim=8):
        self.model = FeaturePageModel(input_dim=input_dim)
        self.model.eval()
        self.mean = torch.zeros(1, input_dim)
        self.std  = torch.ones(1, input_dim)

    def load(self, filepath):
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=torch.device('cpu'))
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.mean = checkpoint['mean']
            self.std  = checkpoint['std']
            self.model.eval()
            print(f"  PageFeaturePredictor : Loaded weights from {filepath}")
        else:
            print(f"  [WARNING] PageFeaturePredictor weights not found at {filepath}. Using random weights.")

    def predict_proba(self, features):
        """
        features: list of lists shape (batch_size, input_dim)
        Returns: list of probabilities of being TRASH (label=1).
        Applies sigmoid on raw logits for inference.
        """
        if not features:
            return []
        with torch.no_grad():
            x      = torch.tensor(features, dtype=torch.float32)
            x      = (x - self.mean) / self.std
            logits = self.model(x).squeeze(-1)   # raw logits
            probs  = torch.sigmoid(logits)        # convert to probability
            if probs.dim() == 0:
                return [probs.item()]
            return probs.tolist()
