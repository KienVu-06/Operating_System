import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Quantum mapping theo loại tiến trình được AI phân loại
# CPU_BOUND  → quantum lớn: chạy lâu, ít page fault, giảm context switch
# IO_BOUND   → quantum nhỏ: hay bị page fault sớm, cấp lớn cũng vô ích
# BALANCED   → quantum trung bình
QUANTUM_MAP = {
    0: 14,   # CPU_BOUND  — đủ dài để giảm context switch, không quá dài gây chờ IO
    1: 6,    # IO_BOUND   — hơi lớn hơn trước để không bị fault liên tục khi quantum quá nhỏ
    2: 10,   # BALANCED   — giữ nguyên, cân bằng giữa 2 loại
}

DEFAULT_QUANTUM    = 10   # Dùng khi chưa đủ dữ liệu (cold start)
MIN_RUNS_TO_INFER  = 2    # Số lần chạy tối thiểu trước khi AI bắt đầu phân loại


class QuantumPredictor:
    """
    Workload Classifier — AI phân loại loại tiến trình dựa trên hành vi runtime.

    Vấn đề với mô hình cũ:
      - Cố đoán "sắp xong chưa?" trên một burst_time được sinh ngẫu nhiên → AI đoán mò.
      - Dùng remaining_burst / process.ptype trực tiếp → Data leakage (gian lận).

    Giải pháp mới — AI làm đúng vai trò của nó:
      - Phân loại hành vi: CPU_BOUND (0) / IO_BOUND (1) / BALANCED (2).
      - Features: 4 đặc trưng OS hoàn toàn quan sát được tại runtime,
                  KHÔNG dùng ptype, KHÔNG dùng remaining_burst.
      - Output: Dynamic quantum phù hợp với từng loại tiến trình.
    """

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",  # Cân bằng mẫu giữa 3 lớp
            random_state=42
        )

    def train(self, training_data):
        """Huấn luyện mô hình phân loại workload từ dữ liệu mô phỏng offline."""
        X = [d[0] for d in training_data]
        y = [d[1] for d in training_data]

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.model.fit(X_tr, y_tr)

        y_pred = self.model.predict(X_te)
        acc    = accuracy_score(y_te, y_pred)
        print(f"  WorkloadClassifier Accuracy : {acc:.2%}")
        print(classification_report(
            y_te, y_pred,
            target_names=["CPU_BOUND", "IO_BOUND", "BALANCED"],
            zero_division=0
        ))

    def decide_quantum(self, process) -> int:
        """
        Quyết định quantum cho lần chạy tiếp theo của process.

        Cold start (chưa đủ dữ liệu):
          → Trả về DEFAULT_QUANTUM để thu thập thêm dữ liệu.

        Sau khi đủ dữ liệu:
          → Trích xuất features hành vi thực tế.
          → AI phân loại loại tiến trình.
          → Trả về quantum tương ứng từ QUANTUM_MAP.
        """
        if process.preempt_count < MIN_RUNS_TO_INFER:
            return DEFAULT_QUANTUM

        features       = self._extract(process)
        predicted_type = int(self.model.predict([features])[0])
        return QUANTUM_MAP.get(predicted_type, DEFAULT_QUANTUM)

    def _extract(self, process) -> list:
        """
        Trích xuất 4 đặc trưng hành vi có thể quan sát được tại runtime.
        KHÔNG dùng process.ptype, KHÔNG dùng remaining_burst.

        Features:
          avg_run          : Trung bình số tick chạy trước khi bị ngắt.
                             CPU_BOUND ≈ 10 (hết quantum), IO_BOUND << 10 (vấp fault).
          page_fault_rate  : Số fault / số lần được cấp CPU.
                             IO_BOUND cao, CPU_BOUND thấp sau vài lần đầu.
          clean_preempt_rate: Tỉ lệ bị ngắt vì hết quantum (không phải fault).
                             CPU_BOUND ≈ 1.0, IO_BOUND ≈ 0.0.
          run_std          : Độ lệch chuẩn độ dài các lần chạy.
                             IO_BOUND biến động nhiều (lúc 2 tick, lúc 6 tick).
                             CPU_BOUND ổn định gần = quantum.
        """
        runs       = process.burst_history   # Danh sách tick thực tế mỗi lần chạy
        total_runs = max(len(runs), 1)

        avg_run           = float(np.mean(runs)) if runs else DEFAULT_QUANTUM
        page_fault_rate   = float(process.page_faults)   / total_runs
        clean_preempt_rate = float(process.preempt_count) / total_runs
        run_std           = float(np.std(runs)) if len(runs) > 1 else 0.0

        return [avg_run, page_fault_rate, clean_preempt_rate, run_std]
