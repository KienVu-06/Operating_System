from .base_allocator import BaseAllocator

FIXED_QUANTUM    = 10
CONFIDENCE_FLOOR = 0.2


class AIAllocator(BaseAllocator):
    """
    CPU : Round Robin with AI-assisted dynamic quantum.
           When AI predicts the process is finishing soon, it extends the
           quantum to let the process complete without an extra context switch.
    RAM : LSTM-predicted page replacement with LRU fallback.
           AI evicts the page least likely to be needed soon.
           Falls back to LRU when prediction confidence is below threshold.
    """

    def __init__(self, quantum_model, page_model, monitor):
        self.quantum_model = quantum_model
        self.page_model    = page_model
        self.monitor       = monitor

    def allocate_cpu(self, ready_queue, current_time):
        process = ready_queue.pop(0)
        process.quantum = self.quantum_model.decide_quantum(process)
        return process

    def handle_page_fault(self, process, page_id, ram):
        seq = process.page_access_seq
        idx = process.current_page_idx
        loaded = ram.get_loaded_pages()  # list of (pid, page_id), oldest first

        predicted_soon, confidence = self.page_model.predict(seq, idx)

        if confidence >= CONFIDENCE_FLOOR:
            self.monitor.record_prediction(used_ai=True)
            victim = self._pick_victim(loaded, predicted_soon, process.pid)

            # --- ĐÃ SỬA: KIỂM TRA ĐIỀU KIỆN NONE ĐỂ KHÔNG BỊ CRASH ---
            if victim is None:
                return ram.evict_lru()  # Lùi về thuật toán an toàn nếu không tìm được victim

            return ram.evict_page(*victim)
        else:
            self.monitor.record_prediction(used_ai=False)
            return ram.evict_lru()

    def _pick_victim(self, loaded_pages, predicted_soon, current_pid):
        # --- ĐÃ SỬA: THÊM GUARD CLAUSE NẾU RAM ĐANG TRỐNG ---
        if not loaded_pages:
            return None

        predicted = set(predicted_soon)
        best = None
        best_score = float("-inf")

        for age, (pid, page) in enumerate(loaded_pages):
            score = 0

            # 1. Quan trọng nhất: page không được dự đoán dùng lại
            if page not in predicted:
                score += 100

            # 2. Ưu tiên LRU
            score += age

            # 3. Chỉ cộng điểm rất nhỏ nếu page của process khác
            if pid != current_pid:
                score += -200

            if score > best_score:
                best_score = score
                best = (pid, page)

        return best