from .base_allocator import BaseAllocator

FIXED_QUANTUM    = 10
CONFIDENCE_FLOOR = 0.7


class AIAllocator(BaseAllocator):
    """
    CPU : Priority-aware Round Robin with dynamic quantum.
           Quantum is set based on predicted remaining burst to
           minimize unnecessary context switches.
    RAM : Markov-predicted page replacement with LRU fallback.
           AI evicts pages least likely to be needed soon,
           falling back to LRU when prediction confidence is low.
    """

    def __init__(self, quantum_model, page_model, monitor):
        self.quantum_model = quantum_model
        self.page_model    = page_model
        self.monitor       = monitor

    # ------------------------------------------------------------------ #
    # CPU
    # ------------------------------------------------------------------ #

    def allocate_cpu(self, ready_queue, current_time):
        # Sort by process type priority: cpu_bound > balanced > io_bound
        ready_queue.sort(key=lambda p: _type_priority(p.ptype), reverse=True)

        process = ready_queue.pop(0)
        predicted = self.quantum_model.predict(process)
        process.quantum = self._smart_quantum(predicted, process.remaining_burst)

        self.monitor.record_quantum(predicted=process.quantum,
                                    actual=process.remaining_burst)
        return process

    def _smart_quantum(self, predicted_remaining, actual_remaining):
        # If predicted to finish within a small margin → extend quantum to finish cleanly
        if predicted_remaining <= FIXED_QUANTUM + 4:
            # Cap at actual remaining so we never over-run
            return min(predicted_remaining + 2, actual_remaining)
        return FIXED_QUANTUM

    # ------------------------------------------------------------------ #
    # RAM
    # ------------------------------------------------------------------ #

    def handle_page_fault(self, process, page_id, ram):
        seq        = process.page_access_seq
        idx        = process.current_page_idx
        loaded     = ram.get_loaded_pages()   # list of (pid, page_id)

        predicted_soon, confidence = self.page_model.predict(seq, idx)

        if confidence >= CONFIDENCE_FLOOR:
            self.monitor.record_prediction(used_ai=True)
            victim = self._pick_victim(loaded, predicted_soon, process.pid)
            return ram.evict_page(*victim)
        else:
            self.monitor.record_prediction(used_ai=False)
            return ram.evict_lru()

    def _pick_victim(self, loaded_pages, predicted_soon, current_pid):
        """
        Eviction priority:
          1. Pages of OTHER processes not in predicted window (safe to evict)
          2. Pages of CURRENT process not in predicted window
          3. Oldest loaded page (LRU fallback)

        predicted_soon contains page_ids for current process only,
        so we must be careful not to incorrectly filter other processes' pages.
        """
        predicted_set = set(predicted_soon)

        # Prefer evicting pages from OTHER processes first
        # (keeps current process's working set warm)
        for pid, page_id in loaded_pages:
            if pid != current_pid:
                return (pid, page_id)

        # If only current process pages in RAM, evict one not needed soon
        for pid, page_id in loaded_pages:
            if pid == current_pid and page_id not in predicted_set:
                return (pid, page_id)

        # All loaded pages are predicted to be needed → fall back to LRU
        return loaded_pages[0]


def _type_priority(ptype):
    from core.process import ProcessType
    return {
        ProcessType.CPU_BOUND: 3,
        ProcessType.BALANCED:  2,
        ProcessType.IO_BOUND:  1,
    }.get(ptype, 1)
