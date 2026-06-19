from .base_allocator import BaseAllocator


class AIAllocator(BaseAllocator):
    """
    CPU : Round Robin với dynamic quantum do AI WorkloadClassifier quyết định.
           AI phân loại hành vi tiến trình (CPU/IO/BALANCED) dựa trên
           dữ liệu runtime quan sát được, KHÔNG đọc process.ptype.
    RAM : MLP-predicted page replacement với LRU fallback.
    """

    def __init__(self, quantum_model, page_model, monitor):
        self.quantum_model      = quantum_model
        self.page_model         = page_model
        self.monitor            = monitor
        self.total_frames_cache = None
        # ptype_cache: chỉ phục vụ page replacement model (handle_page_fault).
        # KHÔNG được dùng cho quyết định quantum — quantum do AI tự suy luận.
        self.ptype_cache = {}

    def allocate_cpu(self, ready_queue, current_time):
        """
        Cấp CPU theo Round Robin với quantum động do AI quyết định.

        AI WorkloadClassifier nhận dữ liệu hành vi thuần runtime
        (burst_history, page_faults, preempt_count) để tự phân loại
        tiến trình — không truy cập process.ptype.
        """
        process = ready_queue.pop(0)
        process.quantum = self.quantum_model.decide_quantum(process)
        return process

    def handle_page_fault(self, process, page_id, ram, current_time) -> int:
        """
        Xử lý page fault bằng MLP page replacement model.
        ptype_cache được xây dựng tại đây (lazy) vì đây là nơi duy nhất dùng nó.
        Việc đọc process.ptype ở đây là hợp lệ vì nó phục vụ page replacement,
        KHÔNG phải quyết định quantum.
        """
        # Cập nhật ptype_cache cho page replacement model
        if process.pid not in self.ptype_cache:
            if process.ptype.value == "cpu_bound":   val = 0
            elif process.ptype.value == "io_bound":  val = 1
            else:                                    val = 2
            self.ptype_cache[process.pid] = val

        if self.total_frames_cache is None:
            self.total_frames_cache = ram.total_frames
            
        loaded    = ram.get_loaded_pages()
        if not loaded:
            return ram.evict_lru()

        n_frames   = len(loaded)
        lru_idx    = {k: i for i, k in enumerate(loaded)}
        frame_ids  = list(ram.frames.keys())
        features_batch = []
        valid_frame_ids = []

        for f_id in frame_ids:
            if f_id not in ram.frame_metadata:
                continue  # skip pending frames
            p_id, pg_id = ram.frames[f_id]
            meta          = ram.frame_metadata[f_id]
            recency       = lru_idx.get((p_id, pg_id), 0)
            frequency     = meta['access_count']
            age           = current_time - meta['load_time']
            time_since_last_access = current_time - meta.get('last_access_time', meta['load_time'])
            ptype_val     = self.ptype_cache.get(p_id, 2)
            recency_ratio = recency / max(n_frames - 1, 1)
            reuse_score   = frequency / (recency + 1)

            features_batch.append([recency, frequency, age, time_since_last_access, ptype_val,
                                    self.total_frames_cache,
                                    recency_ratio, reuse_score])
            valid_frame_ids.append(f_id)

        if not features_batch:
            return ram.evict_lru()

        predicted_times = self.page_model.predict_time(features_batch)

        max_time      = -1.0
        best_frame_id = None

        for i, p_time in enumerate(predicted_times):
            if p_time > max_time:
                max_time      = p_time
                best_frame_id = valid_frame_ids[i]

        TIME_THRESHOLD = 850      # If even the best candidate is needed sooner than 15 ticks, fallback to LRU to avoid noisy decisions during thrashing

        if best_frame_id is not None and max_time >= TIME_THRESHOLD:
            self.monitor.record_prediction(used_ai=True)
            target_pid, target_page_id = ram.frames[best_frame_id]
            return ram.evict_page(target_pid, target_page_id)
        else:
            # Fallback to LRU during severe thrashing (when max_time is too small)
            self.monitor.record_prediction(used_ai=False)
            return ram.evict_lru()