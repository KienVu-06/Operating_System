import random
import numpy as np
from core.process import Process, ProcessType

BURST_RANGE = {
    ProcessType.CPU_BOUND: (20, 50),
    ProcessType.IO_BOUND:  (4,  10),
    ProcessType.BALANCED:  (10, 26),
}

NUM_PAGES = {
    ProcessType.CPU_BOUND: (4,  8),
    ProcessType.IO_BOUND:  (6, 12),
    ProcessType.BALANCED:  (4,  8),
}

SEQ_LENGTH = 60

def random_even(low, high):
    """
    Generate a random even integer in the inclusive range [low, high].
    """
    # Điều chỉnh về số chẵn gần nhất trong khoảng
    if low % 2 != 0:
        low += 1
    if high % 2 != 0:
        high -= 1

    if low > high:
        raise ValueError(f"No even number exists in range [{low}, {high}]")

    return random.randrange(low, high + 1, 2)

def _generate_phase_sequence(num_pages, length, ptype):
    if ptype == ProcessType.CPU_BOUND:
        num_phases = random.randint(1, 2)
        locality = 0.90
        ws_size = min(3, num_pages)
    elif ptype == ProcessType.IO_BOUND:
        num_phases = random.randint(3, 5)
        locality = 0.70
        ws_size = min(6, num_pages)
    else: # BALANCED
        num_phases = random.randint(2, 3)
        locality = 0.85
        ws_size = min(4, num_pages)

    if num_phases <= 0:
        num_phases = 1

    phase_length = length // num_phases
    all_pages = list(range(1, num_pages + 1))
    
    seq = []
    for i in range(num_phases):
        working_set = random.sample(all_pages, k=min(ws_size, len(all_pages)))
        
        # Last phase takes the remainder of the sequence length
        current_phase_len = phase_length if i < num_phases - 1 else length - len(seq)
        
        for _ in range(current_phase_len):
            if random.random() < locality:
                seq.append(random.choice(working_set))
            else:
                seq.append(random.choice(all_pages))
    
    return seq


def generate_processes(n=50, seed=42):
    random.seed(seed)
    types = list(ProcessType)
    procs = []

    for i in range(n):
        ptype = types[i % len(types)]
        num_pages = random.randint(*NUM_PAGES[ptype])
        burst = random_even(*BURST_RANGE[ptype])

        p = Process(
            pid=i + 1,
            name=f"{ptype.value}_{i + 1}",
            ptype=ptype,
            arrival_time=random.randint(0, 120),
            burst_time=burst,
            burst_history=[],
            num_pages=num_pages,
            page_access_seq=_generate_phase_sequence(
                num_pages,
                SEQ_LENGTH,
                ptype,
            ),
        )
        procs.append(p)

    return procs



FINISH_THRESHOLD = 14   # quantum=10 + buffer=4


def generate_training_data(n_processes=800, seed=0):
    """
    Binary classification data for QuantumPredictor.

    THAY DOI:
      Label cu : remaining_burst (regression) - AI gian lan vi remaining la feature truc tiep
      Label moi: 1 neu remaining <= FINISH_THRESHOLD (sap xong -> tang quantum)
                 0 neu remaining >  FINISH_THRESHOLD (con dai  -> giu quantum)
      Features : bo remaining_burst, chi dung lich su va type
                 AI phai thuc su hoc tu pattern, khong doc gia tri san co
    """
    random.seed(seed)
    types   = list(ProcessType)
    type_id = {ProcessType.CPU_BOUND: 0, ProcessType.IO_BOUND: 1, ProcessType.BALANCED: 2}
    data    = []

    for i in range(n_processes):
        ptype = types[i % len(types)]
        burst_time = random_even(*BURST_RANGE[ptype])
        remaining = burst_time
        burst_history = []
        preempt_count = 0

        while remaining > 0:
            hist = burst_history if burst_history else []
            label = 1 if remaining <= FINISH_THRESHOLD else 0

            features = [
                float(np.mean(hist)) if hist else 0.0,
                float(np.std(hist)) if len(hist) > 1 else 0.0,
                float(np.max(hist)) if hist else 0.0,
                float(hist[-1]) if hist else 0.0,
                float(preempt_count),
                float(type_id[ptype]),
            ]

            data.append((features, label))

            run = min(10, remaining)
            burst_history.append(run)
            remaining -= run
            preempt_count += 1
            
    return data
