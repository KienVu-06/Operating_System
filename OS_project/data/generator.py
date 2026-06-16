import random
from core.process import Process, ProcessType

BURST_RANGE = {
    ProcessType.CPU_BOUND: (20, 50),
    ProcessType.IO_BOUND:  (3,  10),
    ProcessType.BALANCED:  (10, 25),
}

NUM_PAGES = {
    ProcessType.CPU_BOUND: (4,  8),
    ProcessType.IO_BOUND:  (6, 12),
    ProcessType.BALANCED:  (4,  8),
}

SEQ_LENGTH = 60   # longer sequence → Markov learns patterns better


def _cyclic(num_pages, length):
    """cpu_bound: [1,2,3,4,1,2,3,4,...] — strong repeating pattern."""
    cycle = list(range(1, min(4, num_pages) + 1))
    return [cycle[i % len(cycle)] for i in range(length)]


def _random_seq(num_pages, length):
    """io_bound: irregular — Markov falls back to LRU."""
    pages = list(range(1, num_pages + 1))
    return [random.choice(pages) for _ in range(length)]


def _mixed(num_pages, length):
    """balanced: first half cyclic, second half random."""
    half = length // 2
    return _cyclic(num_pages, half) + _random_seq(num_pages, length - half)


_PATTERN = {
    ProcessType.CPU_BOUND: _cyclic,
    ProcessType.IO_BOUND:  _random_seq,
    ProcessType.BALANCED:  _mixed,
}


def generate_processes(n=50, seed=42):
    random.seed(seed)
    types = list(ProcessType)
    procs = []

    for i in range(n):
        ptype     = types[i % len(types)]
        num_pages = random.randint(*NUM_PAGES[ptype])
        burst     = random.randint(*BURST_RANGE[ptype])

        p = Process(
            pid             = i + 1,
            name            = f"{ptype.value}_{i+1}",
            ptype           = ptype,
            arrival_time    = random.randint(0, 120),   # wider spread → response_time > 0
            burst_time      = burst,
            burst_history   = [],
            num_pages       = num_pages,
            page_access_seq = _PATTERN[ptype](num_pages, SEQ_LENGTH),
        )
        procs.append(p)

    return procs


def generate_training_data(n_processes=800, seed=0):
    """
    Produce (features, remaining_burst) pairs for QuantumPredictor.
    Simulates fixed-quantum preemptions — no allocator involved.
    """
    import numpy as np
    random.seed(seed)
    types   = list(ProcessType)
    type_id = {ProcessType.CPU_BOUND: 0, ProcessType.IO_BOUND: 1, ProcessType.BALANCED: 2}
    data    = []

    for i in range(n_processes):
        ptype         = types[i % len(types)]
        burst_time    = random.randint(*BURST_RANGE[ptype])
        remaining     = burst_time
        burst_history = []
        preempt_count = 0

        while remaining > 0:
            hist     = burst_history if burst_history else [burst_time]
            features = [
                float(np.mean(hist)),
                float(np.std(hist)) if len(hist) > 1 else 0.0,
                float(np.max(hist)),
                float(hist[-1]),
                float(preempt_count),
                float(remaining),
                float(type_id[ptype]),
            ]
            data.append((features, float(remaining)))

            run = min(10, remaining)
            burst_history.append(run)
            remaining     -= run
            preempt_count += 1

    return data
