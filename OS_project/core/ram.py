from collections import OrderedDict


class RAMManager:
    def __init__(self, total_frames=32):
        self.total_frames = total_frames
        # frame_id → (pid, page_id)
        self.frames: dict = {}
        self._lru: OrderedDict = OrderedDict()
        self.frame_metadata: dict = {}
        self.pending_loads = set()

    def has_free_frame(self):
        return len(self.frames) + len(self.pending_loads) < self.total_frames

    def get_free_frame(self):
        """Return a genuinely free frame_id (not occupied after evictions)."""
        occupied = set(self.frames.keys()) | self.pending_loads
        for i in range(self.total_frames):
            if i not in occupied:
                self.pending_loads.add(i)
                return i
        raise RuntimeError("No free frame available — call has_free_frame() first!")

    def load_page(self, frame_id, pid, page_id, current_time=0):
        if frame_id in self.pending_loads:
            self.pending_loads.remove(frame_id)
        self.frames[frame_id] = (pid, page_id)
        self._lru[(pid, page_id)] = frame_id
        self._lru.move_to_end((pid, page_id))
        self.frame_metadata[frame_id] = {
            'load_time': current_time,
            'access_count': 1,
            'last_access_time': current_time
        }

    def access_page(self, pid, page_id, current_time=0):
        key = (pid, page_id)
        if key in self._lru:
            self._lru.move_to_end(key)
            frame_id = self._lru[key]
            # Guard: metadata may not exist if the frame is still being loaded
            if frame_id in self.frame_metadata:
                self.frame_metadata[frame_id]['access_count'] += 1
                self.frame_metadata[frame_id]['last_access_time'] = current_time

    def is_page_loaded(self, pid, page_id):
        return (pid, page_id) in self._lru

    def evict_lru(self):
        key, frame_id = self._lru.popitem(last=False)
        del self.frames[frame_id]
        if frame_id in self.frame_metadata:
            del self.frame_metadata[frame_id]
        return frame_id

    def evict_page(self, pid, page_id):
        """Evict a specific page chosen by AI. Returns frame_id."""
        key = (pid, page_id)
        if key not in self._lru:
            print(f"[AI] Invalid page {key}, fallback to LRU")
            return self.evict_lru()
        frame_id = self._lru.pop(key)
        del self.frames[frame_id]
        if frame_id in self.frame_metadata:
            del self.frame_metadata[frame_id]
        return frame_id

    def get_loaded_pages(self):
        """Return list of (pid, page_id) currently in RAM, oldest first."""
        return list(self._lru.keys())

    @property
    def utilization(self):
        return len(self.frames) / self.total_frames
