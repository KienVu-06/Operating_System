import heapq
from .event import Event, EventType
from .process import ProcessState
from .ram import RAMManager

PAGE_LOAD_DELAY = 3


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
        self._cpu_idle   = 0    # ticks where CPU had nothing to run
        self._last_idle_start = -1

    def run(self):
        self._seed_arrivals()
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.clock = event.time
            self._dispatch(event)
        self.monitor.simulation_time = self.clock
        # cpu_busy = sim_time - idle_time (single core)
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
            self.ready_queue.append(p)
            self.monitor.record_arrival(p)
            self._try_schedule()

        elif event.etype == EventType.CPU_BURST_END:
            self._handle_burst_end(p)

        elif event.etype == EventType.PAGE_FAULT:
            self._handle_page_fault(p)

        elif event.etype == EventType.PAGE_LOADED:
            p.state = ProcessState.READY
            self.ready_queue.append(p)
            self.running = None
            self._try_schedule()

        elif event.etype == EventType.PROCESS_FINISH:
            p.record_finish(self.clock)
            self.monitor.record_finish(p)
            self.running = None
            self._try_schedule()

    def _try_schedule(self):
        if self.running is not None:
            return
        if not self.ready_queue:
            if self._last_idle_start < 0:
                self._last_idle_start = self.clock
            return

        # CPU was idle from _last_idle_start until now
        if self._last_idle_start >= 0:
            self._cpu_idle += self.clock - self._last_idle_start
            self._last_idle_start = -1

        p = self.allocator.allocate_cpu(self.ready_queue, self.clock)
        self.running = p
        p.state = ProcessState.RUNNING

        if p.start_time == -1:
            p.start_time = self.clock

        # Check if next page access causes a fault before running
        if self._next_page_faults(p):
            self.running = None
            self._push(EventType.PAGE_FAULT, p, self.clock)
            return

        run = min(p.quantum, p.remaining_burst)
        p.remaining_burst -= run

        # Advance page pointer proportionally through the burst
        self._advance_pages(p, run)

        finish = self.clock + run
        if p.remaining_burst <= 0:
            self._push(EventType.PROCESS_FINISH, p, finish)
        else:
            self._push(EventType.CPU_BURST_END, p, finish)

    def _next_page_faults(self, p):
        """Check if the immediately next page is missing from RAM."""
        idx = p.current_page_idx
        if idx >= len(p.page_access_seq):
            return False
        page_id = p.page_access_seq[idx]
        p.page_references += 1
        if not self.ram.is_page_loaded(p.pid, page_id):
            p.page_faults += 1
            self.monitor.record_page_fault()
            return True
        self.ram.access_page(p.pid, page_id)
        return False

    def _advance_pages(self, p, ticks):
        """Simulate page accesses during a CPU burst (1 page per 2 ticks)."""
        accesses = ticks // 2
        for _ in range(accesses):
            idx = p.current_page_idx + 1
            if idx >= len(p.page_access_seq):
                break
            page_id = p.page_access_seq[idx]
            p.page_references += 1
            if self.ram.is_page_loaded(p.pid, page_id):
                self.ram.access_page(p.pid, page_id)
            p.current_page_idx = idx

    def _handle_burst_end(self, p):
        p.context_switches += 1
        p.preempt_count    += 1
        p.burst_history.append(p.quantum)
        self.monitor.record_context_switch()
        p.state  = ProcessState.READY
        self.running = None
        self.ready_queue.append(p)
        self._try_schedule()

    def _handle_page_fault(self, p):
        p.state = ProcessState.WAITING
        self.running = None

        page_id = p.page_access_seq[p.current_page_idx]

        if self.ram.has_free_frame():
            frame_id = self.ram.get_free_frame()
        else:
            frame_id = self.allocator.handle_page_fault(p, page_id, self.ram)

        self.ram.load_page(frame_id, p.pid, page_id)
        p.current_page_idx += 1
        self._push(EventType.PAGE_LOADED, p, self.clock + PAGE_LOAD_DELAY)
        self._try_schedule()
