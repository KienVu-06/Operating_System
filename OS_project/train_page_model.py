import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from data.generator import generate_processes
from core.engine import SimulatorEngine
from allocators.baseline import BaselineAllocator
from ml.page_classifier import FeaturePageModel
from monitor.performance import PerformanceMonitor



class DataHook:
    def __init__(self, engine, frame_count):
        self.engine      = engine
        self.frame_count = frame_count
        self.access_log  = []
        self.snapshot_log= []
        # Build O(1) ptype lookup once
        self.ptype_map   = {}
        for proc in engine.processes:
            v = proc.ptype.value
            if   v == "cpu_bound": self.ptype_map[proc.pid] = 0
            elif v == "io_bound":  self.ptype_map[proc.pid] = 1
            else:                  self.ptype_map[proc.pid] = 2

        self.orig_access = engine.ram.access_page
        self.orig_fault  = engine._handle_page_fault
        self.engine.ram.access_page     = self.hooked_access
        self.engine._handle_page_fault  = self.hooked_fault

    def hooked_access(self, pid, page_id, current_time=0):
        self.orig_access(pid, page_id, current_time)
        self.access_log.append((current_time, pid, page_id))

    def hooked_fault(self, p):
        state   = []
        loaded  = self.engine.ram.get_loaded_pages()
        n_frames= len(loaded)
        lru_idx = {k: i for i, k in enumerate(loaded)}
        for frame_id, (pid, page_id) in list(self.engine.ram.frames.items()):
            # Skip frames whose metadata isn't ready yet (still pending)
            if frame_id not in self.engine.ram.frame_metadata:
                continue
            meta          = self.engine.ram.frame_metadata[frame_id]
            recency       = lru_idx.get((pid, page_id), 0)
            frequency     = meta['access_count']
            age           = self.engine.clock - meta['load_time']
            time_since_last_access = self.engine.clock - meta.get('last_access_time', meta['load_time'])
            ptype_val     = self.ptype_map.get(pid, 2)
            # Normalized features for frame-count independence
            recency_ratio = recency / max(n_frames - 1, 1)   # 0.0 (MRU) to 1.0 (LRU)
            reuse_score   = frequency / (recency + 1)         # high = frequently used relative to recency
            features = [recency, frequency, age, time_since_last_access, ptype_val, self.frame_count,
                        recency_ratio, reuse_score]
            state.append({'pid': pid, 'page_id': page_id, 'features': features})
        self.snapshot_log.append((self.engine.clock, state))
        self.orig_fault(p)

def generate_offline_data(n_processes=100):
    processes = generate_processes(n=n_processes, seed=42)
    frames_list = [16, 32, 48]
    dataset = []
    for f in frames_list:
        print(f"Simulating frames={f} for data collection...")
        procs = copy.deepcopy(processes)
        monitor = PerformanceMonitor("Train")
        engine = SimulatorEngine(procs, BaselineAllocator(), monitor, total_frames=f)
        hook = DataHook(engine, f)
        engine.run()
        print(f"Labeling {len(hook.snapshot_log)} snapshots for frames={f}...")
        # Precompute access times for quick lookup
        accesses = {}
        for t, pid, page_id in hook.access_log:
            if (pid, page_id) not in accesses:
                accesses[(pid, page_id)] = []
            accesses[(pid, page_id)].append(t)

        for clock_T, state in hook.snapshot_log:
            for item in state:
                features = item['features']
                pid, page_id = item['pid'], item['page_id']
                acc_list = accesses.get((pid, page_id), [])
                
                next_t = None
                for t in acc_list:
                    if t > clock_T:
                        next_t = t
                        break
                        
                if next_t is not None:
                    label = min(next_t - clock_T, 1000) # cap at 1000 ticks
                else:
                    label = 1000 # max penalty for never accessed again
                    
                dataset.append((features, float(label)))
    return dataset

def train_page_model():
    dataset = generate_offline_data(50)  # 30 procs × 3 frame configs, K=30 for balanced labels
    print(f"Total samples: {len(dataset)}")
    if not dataset:
        print("No data collected!")
        return
        
    X = torch.tensor([d[0] for d in dataset], dtype=torch.float32)
    Y_raw = [d[1] for d in dataset]
    
    # For regression, no class balance calculation needed
    # Compute basic stats
    mean_label = sum(Y_raw) / len(Y_raw)
    max_label = max(Y_raw)
    print(f"  Label stats    : Mean = {mean_label:.1f} ticks, Max = {max_label:.1f} ticks")
    
    # Normalize features for better MLP training
    X_mean = X.mean(dim=0, keepdim=True)
    X_std  = X.std(dim=0, keepdim=True)
    X_std[X_std == 0] = 1.0  # avoid div by zero
    X_norm = (X - X_mean) / X_std
    
    Y = torch.tensor([[d[1]] for d in dataset], dtype=torch.float32)
    
    tensor_ds = TensorDataset(X_norm, Y)
    loader = DataLoader(tensor_ds, batch_size=128, shuffle=True)
    
    model = FeaturePageModel(input_dim=8)
    criterion  = nn.MSELoss()
    optimizer  = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
    
    print("Training model...")
    for epoch in range(20):
        model.train()
        total_loss = 0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        if (epoch+1) % 5 == 0:
            print(f"  Epoch {epoch+1}/20, Loss: {total_loss/len(loader):.4f}, LR: {scheduler.get_last_lr()[0]:.5f}")
        
    os.makedirs("models", exist_ok=True)
    # Save weights and normalization stats
    torch.save({
        'model_state_dict': model.state_dict(),
        'mean': X_mean,
        'std': X_std
    }, "models/page_classifier_weights.pth")
    print("Saved model to models/page_classifier_weights.pth")

if __name__ == "__main__":
    train_page_model()
