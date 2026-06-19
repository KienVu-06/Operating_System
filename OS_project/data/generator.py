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



# Xác suất vấp page fault mô phỏng theo locality của từng loại tiến trình.
# CPU_BOUND locality=0.90 → ít fault; IO_BOUND locality=0.70 → nhiều fault.
FAULT_PROB = {
    ProcessType.CPU_BOUND: 0.10,   # 1 - 0.90
    ProcessType.IO_BOUND:  0.30,   # 1 - 0.70
    ProcessType.BALANCED:  0.15,   # 1 - 0.85
}

# Quantum mặc định dùng trong vòng lặp mô phỏng sinh dữ liệu
SIM_QUANTUM = 10


def generate_training_data(n_processes=800, seed=0):
    """
    Sinh dữ liệu huấn luyện cho WorkloadClassifier (thay thế binary classifier cũ).

    THAY ĐỔI SO VỚI TRƯỚC:
      Features cũ : burst_history stats + preempt_count + ptype (gian lận — dùng ptype trực tiếp)
      Label cũ    : Binary — "sắp xong chưa?" (đoán mò vì burst_time ngẫu nhiên)

      Features mới: 4 đặc trưng hành vi OS quan sát được tại runtime:
                    avg_run, page_fault_rate, clean_preempt_rate, run_std
                    → KHÔNG dùng ptype, KHÔNG dùng remaining_burst
      Label mới   : Loại tiến trình (0=CPU_BOUND, 1=IO_BOUND, 2=BALANCED)
                    → AI thực sự học cách nhận diện loại tiến trình từ hành vi

    Mô phỏng page fault:
      Mỗi lượt chạy, xác suất vấp fault được lấy từ FAULT_PROB theo ptype.
      Nếu fault xảy ra, lượt đó chạy được một số tick ngẫu nhiên < quantum.
      → Tạo ra sự khác biệt rõ ràng giữa avg_run và page_fault_rate của 3 loại.
    """
    random.seed(seed)
    types   = list(ProcessType)
    type_id = {ProcessType.CPU_BOUND: 0, ProcessType.IO_BOUND: 1, ProcessType.BALANCED: 2}
    data    = []

    for i in range(n_processes):
        ptype      = types[i % len(types)]
        burst_time = random_even(*BURST_RANGE[ptype])
        remaining  = burst_time
        fault_prob = FAULT_PROB[ptype]

        burst_history      = []   # Số tick thực chạy mỗi lượt
        page_fault_count   = 0    # Tổng số lần vấp fault
        preempt_count      = 0    # Tổng số lần bị lấy CPU (fault + hết quantum)

        while remaining > 0:
            # --- Mô phỏng một lượt cấp CPU ---
            got_fault = random.random() < fault_prob

            if got_fault:
                # Vấp fault giữa chừng → chỉ chạy được 1 đến (quantum-1) tick
                ticks_run = random.randint(1, max(1, SIM_QUANTUM - 1))
                ticks_run = min(ticks_run, remaining)
                page_fault_count += 1
            else:
                # Chạy hết quantum hoặc kết thúc sạch
                ticks_run = min(SIM_QUANTUM, remaining)

            burst_history.append(ticks_run)
            preempt_count += 1
            remaining     -= ticks_run

            # --- Thu thập snapshot tại điểm này ---
            # Chỉ ghi nhận khi đã có ít nhất MIN_RUNS_TO_INFER lượt
            # (giống runtime: AI không dự đoán khi cold start)
            if len(burst_history) >= 2:
                total_runs         = len(burst_history)
                avg_run            = float(np.mean(burst_history))
                page_fault_rate    = float(page_fault_count)  / total_runs
                clean_preempt_rate = float(preempt_count)     / total_runs
                run_std            = float(np.std(burst_history))

                features = [avg_run, page_fault_rate, clean_preempt_rate, run_std]
                label    = type_id[ptype]   # 0 / 1 / 2
                data.append((features, label))

    return data
