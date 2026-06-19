from collections import OrderedDict


class RAMManager:
    def __init__(self, total_frames=32):
        self.total_frames = total_frames
        # frame_id → (pid, page_id)
        self.frames: dict = {}
        self._lru: OrderedDict = OrderedDict()

    def has_free_frame(self):
        return len(self.frames) < self.total_frames

    def get_free_frame(self):
        """Return a genuinely free frame_id (not occupied after evictions)."""
        occupied = set(self.frames.keys())
        for i in range(self.total_frames):
            if i not in occupied:
                return i
        raise RuntimeError("No free frame available — call has_free_frame() first!")

    def load_page(self, frame_id, pid, page_id):
        self.frames[frame_id] = (pid, page_id)
        self._lru[(pid, page_id)] = frame_id
        self._lru.move_to_end((pid, page_id))

    def access_page(self, pid, page_id):
        key = (pid, page_id)
        if key in self._lru:
            self._lru.move_to_end(key)

    def is_page_loaded(self, pid, page_id):
        return (pid, page_id) in self._lru

    def evict_lru(self):
        key, frame_id = self._lru.popitem(last=False)
        del self.frames[frame_id]
        return frame_id

    def evict_page(self, pid, page_id):
        """Evict a specific page chosen by AI. Returns frame_id."""
        key = (pid, page_id)
        if key not in self._lru:
            print(f"[AI] Invalid page {key}, fallback to LRU")
            return self.evict_lru()
        frame_id = self._lru.pop(key)
        del self.frames[frame_id]
        return frame_id

    def get_loaded_pages(self):
        """Return list of (pid, page_id) currently in RAM, oldest first."""
        return list(self._lru.keys())

    @property
    def utilization(self):
        return len(self.frames) / self.total_frames
