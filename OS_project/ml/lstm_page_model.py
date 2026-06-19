import torch
import torch.nn as nn
import os

VOCAB_SIZE = 64
class PageLSTM(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embedding_dim=16, hidden_dim=32):
        super(PageLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x shape: (batch, seq_len)
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        # We only care about the prediction after the last step
        last_out = lstm_out[:, -1, :]
        logits = self.fc(last_out)
        return logits

class LSTMPagePredictor:
    """
    LSTM-based page predictor using PyTorch.
    """
    LOOKAHEAD = 5
    SEQ_LEN = 10  # Look back at last 10 pages to predict

    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab_size = vocab_size
        self.model = PageLSTM(vocab_size=vocab_size)
        self.model.eval() # Default to eval mode

    def load(self, filepath):
        if os.path.exists(filepath):
            self.model.load_state_dict(torch.load(filepath, map_location=torch.device('cpu')))
            self.model.eval()
            print(f"  LSTMPagePredictor    : Loaded weights from {filepath}")
        else:
            print(f"  [WARNING] LSTM weights not found at {filepath}. Using random weights.")

    def predict(self, seq, current_idx):
        """
        Returns
        -------
        predicted_soon : list[int]
            Các page dự đoán sẽ được truy cập trong LOOKAHEAD bước tới.

        confidence : float
            Độ tin cậy của toàn bộ chuỗi dự đoán (0~1).
        """

        if current_idx < 1:
            return [], 0.0

        predicted_soon = []
        probs_list = []

        # -------------------------
        # Build history
        # -------------------------
        start = max(0, current_idx - self.SEQ_LEN)
        history = seq[start:current_idx]

        while len(history) < self.SEQ_LEN:
            history = [0] + history

        current_history = history.copy()

        # -------------------------
        # Multi-step prediction
        # -------------------------
        with torch.no_grad():

            for _ in range(self.LOOKAHEAD):
                x = torch.tensor([current_history], dtype=torch.long)

                logits = self.model(x)

                probs = torch.softmax(logits, dim=-1)[0]

                best_prob, best_page = torch.max(probs, dim=0)

                best_prob = float(best_prob.item())
                best_page = int(best_page.item())

                probs_list.append(best_prob)
                predicted_soon.append(best_page)

                current_history = current_history[1:] + [best_page]

        # --------------------------------------------------
        # Weighted confidence
        # --------------------------------------------------
        weights = [5, 4, 3, 2, 1][:len(probs_list)]

        weighted_conf = sum(
            p * w for p, w in zip(probs_list, weights)
        ) / sum(weights)

        # --------------------------------------------------
        # Penalty nếu có bước quá không chắc
        # --------------------------------------------------
        min_prob = min(probs_list)

        if min_prob < 0.30:
            weighted_conf *= 0.70

        elif min_prob < 0.50:
            weighted_conf *= 0.85

        confidence = weighted_conf

        return predicted_soon, confidence
