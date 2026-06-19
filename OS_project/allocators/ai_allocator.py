from .base_allocator import BaseAllocator
from ml.page_classifier import CONFIDENCE_THRESHOLD


class AIAllocator(BaseAllocator):
    """
    CPU : Round Robin with AI-assisted dynamic quantum.
    RAM : MLP-predicted page replacement with LRU fallback via Confidence Threshold.
    """

    def __init__(self, quantum_model, page_model, monitor):
        self.quantum_model = quantum_model
        self.page_model    = page_model
        self.monitor       = monitor
        self.total_frames_cache = None
        self.ptype_cache = {}

    def allocate_cpu(self, ready_queue, current_time):
        process = ready_queue.pop(0)
        
        if process.pid not in self.ptype_cache:
            if process.ptype.value == "cpu_bound": val = 0
            elif process.ptype.value == "io_bound": val = 1
            else: val = 2
            self.ptype_cache[process.pid] = val
            
        process.quantum = self.quantum_model.decide_quantum(process)
        return process

    def handle_page_fault(self, process, page_id, ram, current_time) -> int:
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

        probs = self.page_model.predict_proba(features_batch)
        
        max_prob = -1.0
        best_frame_id = None
        
        for i, prob in enumerate(probs):
            if prob > max_prob:
                max_prob = prob
                best_frame_id = valid_frame_ids[i]
                
        if max_prob >= CONFIDENCE_THRESHOLD and best_frame_id is not None:
            self.monitor.record_prediction(used_ai=True)
            target_pid, target_page_id = ram.frames[best_frame_id]
            return ram.evict_page(target_pid, target_page_id)
        else:
            self.monitor.record_prediction(used_ai=False)
            return ram.evict_lru()