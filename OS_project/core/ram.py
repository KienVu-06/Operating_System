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
            
        # Clean up old ghost page from _lru if the frame is being overwritten
        if frame_id in self.frames:
            old_key = self.frames[frame_id]
            if old_key in self._lru:
                del self._lru[old_key]
                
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
        if (pid, page_id) not in self._lru:
            return False
        frame_id = self._lru[(pid, page_id)]
        # Must verify it is actually in self.frames. If a frame was overwritten 
        # (due to the pending_loads race condition where two processes grab the same frame),
        # the old page becomes a "ghost" in _lru but is no longer physically in RAM.
        return self.frames.get(frame_id) == (pid, page_id)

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

    def release_process_pages(self, pid):
        """
        Giải phóng tất cả frames đang giữ các trang của process có pid này.
        Được gọi khi process kết thúc (PROCESS_FINISH).

        Đây là hành vi chuẩn của OS thực: khi một tiến trình terminate,
        kernel lập tức thu hồi toàn bộ bộ nhớ vật lý của nó để
        các tiến trình khác có thể sử dụng — không cần chờ LRU evict.
        """
        # Thu thập tất cả frame thuộc pid này
        frames_to_free = [
            (key, frame_id)
            for key, frame_id in self._lru.items()
            if key[0] == pid
        ]
        for key, frame_id in frames_to_free:
            del self._lru[key]
            # Guard: frame có thể đang trong pending_loads (chưa load xong từ disk)
            if frame_id in self.frames:
                del self.frames[frame_id]
            if frame_id in self.frame_metadata:
                del self.frame_metadata[frame_id]
            # Nếu frame vẫn đang pending, xóa khỏi pending_loads luôn
            self.pending_loads.discard(frame_id)


    @property
    def utilization(self):
        return len(self.frames) / self.total_frames
