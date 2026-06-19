import heapq

from .event import Event, EventType
from .process import ProcessState
from .ram import RAMManager

PAGE_LOAD_DELAY        = 3   # ticks to load a page from disk
CONTEXT_SWITCH_PENALTY = 1   # ticks CPU is idle after each context switch
PAGE_FAULT_PENALTY     = 2   # additional ticks CPU stalls on a page fault interrupt


class SimulatorEngine:

    def __init__(self, processes, allocator, monitor, total_frames=16):
        self.processes   = processes
        self.allocator   = allocator
        self.monitor     = monitor
        self.ram         = RAMManager(total_frames)
        self.clock       = 0
        self.event_queue = []
        self.ready_queue = []
        self.running     = None
        self._cpu_idle   = 0
        self._last_idle_start = -1
        # Per-process dict instead of a shared FIFO queue.
        # Fixes heapq tie-breaking race: when >=2 PAGE_LOADED events fire at
        # the same simulation tick, a shared queue.Queue() would give the wrong
        # (frame_id, page_id) to the wrong process. Keying by pid is safe because
        # one process can only have one outstanding page load at a time.
        self.disk: dict = {}  # pid -> (frame_id, pid, page_id)

    def run(self):
        self._seed_arrivals()
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.clock = event.time
            self._dispatch(event)
        self.monitor.simulation_time = self.clock
        self.monitor.cpu_busy_ticks  = self.clock - self._cpu_idle

    def _seed_arrivals(self):
        for p in self.processes:
            p.init_runtime()
            self._push(EventType.PROCESS_ARRIVE, p, p.arrival_time)

    def _push(self, etype, process, time):
        heapq.heappush(self.event_queue, Event(time, etype, process))

    def _dispatch(self, event):
        p = event.process
        if event.etype == EventType.PROCESS_ARRIVE:
            p.state = ProcessState.READY
            self.ready_queue.append(p)
            self.monitor.record_arrival(p)
            self._try_schedule()

        elif event.etype == EventType.CPU_BURST_END:
            self._handle_burst_end(p)

        elif event.etype == EventType.PAGE_FAULT:
            self._handle_page_fault(p)

        elif event.etype == EventType.PAGE_LOADED:
            frame_id, pid, page_id = self.disk.pop(p.pid)
            self.ram.load_page(frame_id, pid, page_id, self.clock)
            p.state = ProcessState.READY
            self.ready_queue.append(p)
            self._try_schedule()

        elif event.etype == EventType.PROCESS_FINISH:
            p.record_finish(self.clock)
            self.monitor.record_finish(p)
            # Giải phóng tất cả frames của process vừa kết thúc.
            # OS thực tế thu hồi bộ nhớ ngay lập tức khi process terminate,
            # không chờ LRU evict — giúp các process đang chạy có thêm frames.
            self.ram.release_process_pages(p.pid)
            self.running = None
            self._try_schedule()

        elif event.etype == EventType.CPU_IDLE_END:
            p.state = ProcessState.READY
            self.ready_queue.append(p)
            self.running = None
            self._try_schedule()

    def _try_schedule(self):
        if self.running is not None:
            return
        if not self.ready_queue:
            if self._last_idle_start < 0:
                self._last_idle_start = self.clock
            return

        # Account for idle time since last idle started
        if self._last_idle_start >= 0:
            self._cpu_idle += self.clock - self._last_idle_start
            self._last_idle_start = -1

        p = self.allocator.allocate_cpu(self.ready_queue, self.clock)
        self.running = p
        p.state = ProcessState.RUNNING
        self.monitor.record_frame_utilization(self.ram)   # Ghi lại peak utilization
        ticks_runnable, fault_page_idx = self._scan_ahead(p)

        if ticks_runnable == 0:
            self.running = "PENALTY"
            fault_time = self.clock + PAGE_FAULT_PENALTY
            self._push(EventType.PAGE_FAULT, p, fault_time)
            return

        # Process runs for ticks_runnable ticks
        if p.start_time == -1:
            p.start_time = self.clock

        run = min(ticks_runnable, p.remaining_burst)
        p.remaining_burst -= run
        self._advance_pages(p, run)

        finish_time = self.clock + run

        if p.remaining_burst <= 0:
            self._push(EventType.PROCESS_FINISH, p, finish_time)

        elif fault_page_idx is not None:
            p.burst_history.append(run)
            p.preempt_count    += 1
            self.monitor.record_context_switch()
            self.running = "PENALTY"
            self._push(EventType.PAGE_FAULT, p, finish_time + PAGE_FAULT_PENALTY)

        else:
            # Ran full quantum cleanly → normal context switch
            self._push(EventType.CPU_BURST_END, p, finish_time)

    def _scan_ahead(self, p):
        seq = p.page_access_seq
        accesses_in_quantum = max(p.quantum // 2, 1)

        for step in range(accesses_in_quantum):
            idx = p.current_page_idx + step
            if idx >= len(seq):
                break
            if not self.ram.is_page_loaded(p.pid, seq[idx]):
                return step * 2, idx  # step=0 → ticks=0 (immediate fault)

        return p.quantum, None

    def _advance_pages(self, p, ticks):
        """Advance page pointer by ticks//2 pages, recording accesses.

        Each pair of CPU ticks corresponds to one page access. We use
        max(steps, 1) when ticks>0 so that a final 1-tick burst (e.g.
        remaining_burst=1) still records at least one page reference
        instead of zero (which would silently under-count page_references).
        """
        if ticks <= 0:
            return
        steps = max(ticks // 2, 1)
        for _ in range(steps):

            if p.current_page_idx >= len(p.page_access_seq):
                break

            page_id = p.page_access_seq[p.current_page_idx]
            p.page_references += 1
            if self.ram.is_page_loaded(p.pid, page_id):
                self.ram.access_page(p.pid, page_id, self.clock)

            # Move to the next page for the next access.
            p.current_page_idx += 1

    def _handle_burst_end(self, p):
        """Full quantum used — preempt and apply context switch penalty."""
        p.context_switches += 1
        p.preempt_count    += 1
        p.burst_history.append(p.quantum)
        self.monitor.record_context_switch()
        p.state      = ProcessState.READY
        self.running = "PENALTY"
        self._push(EventType.CPU_IDLE_END, p, self.clock + CONTEXT_SWITCH_PENALTY)

    def _handle_page_fault(self, p):
        p.state      = ProcessState.WAITING
        self.running = None
        p.page_faults += 1
        self.monitor.record_page_fault()
        page_id = p.page_access_seq[p.current_page_idx]

        if self.ram.has_free_frame():
            frame_id = self.ram.get_free_frame()
        else:
            frame_id = self.allocator.handle_page_fault(p, page_id, self.ram, self.clock)
            # Note: evicted frame is now also added to pending_loads by the ram manager
            # to prevent other processes from grabbing it before the load finishes.
        load_done = self.clock + PAGE_LOAD_DELAY
        p.page_fault_ticks += (PAGE_LOAD_DELAY + PAGE_FAULT_PENALTY)
        self.disk[p.pid] = (frame_id, p.pid, page_id)
        self._push(EventType.PAGE_LOADED, p, load_done)
        self._try_schedule()
