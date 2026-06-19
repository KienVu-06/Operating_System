import os
import torch
import torch.nn as nn
import torch.optim as optim
from data.generator import generate_processes
from ml.lstm_page_model import PageLSTM, LSTMPagePredictor, VOCAB_SIZE

# Ensure models dir exists
if not os.path.exists("models"):
    os.makedirs("models")

def prepare_data(sequences, seq_len=10):
    X = []
    y = []
    for seq in sequences:
        for i in range(len(seq) - seq_len):
            X.append(seq[i:i+seq_len])
            y.append(seq[i+seq_len])
    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def train():
    print(">>> Generating training data (1000 processes)...")
    # Use a different seed for training to prevent data leakage
    processes = generate_processes(n=1000, seed=123)
    sequences = [p.page_access_seq for p in processes]

    print(">>> Preparing dataset for LSTM...")
    X, y = prepare_data(sequences, seq_len=LSTMPagePredictor.SEQ_LEN)
    
    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

    print(">>> Initializing model...")
    # Find max page number to set vocab size (must cover all generated pages)
    max_page = max([max(seq) for seq in sequences]) + 1
    vocab_size = max(50, max_page) # At least 50
    
    model = PageLSTM(vocab_size=VOCAB_SIZE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    epochs = 5
    print(f">>> Training LSTM for {epochs} epochs...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"    Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")

    weights_path = "models/lstm_weights.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"\n[Saved] LSTM weights to {weights_path}")

if __name__ == "__main__":
    train()
