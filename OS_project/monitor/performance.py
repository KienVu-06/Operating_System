from dataclasses import dataclass


@dataclass
class Metrics:
    label:                  str   = ""
    avg_waiting_time:       float = 0
    avg_turnaround_time:    float = 0
    avg_response_time:      float = 0
    total_context_switches: int   = 0
    cpu_utilization:        float = 0
    throughput:             float = 0
    total_page_faults:      int   = 0
    page_fault_rate:        float = 0
    frame_utilization:      float = 0
    ai_prediction_count:    int   = 0
    lru_fallback_count:     int   = 0
    simulation_time:        int   = 0


class PerformanceMonitor:

    # Composite score weights (Balanced General Purpose OS):
    # avg_waiting (20%) + avg_response (15%) + context_switches (10%) + page_faults (30%) + sim_time (25%)
    WEIGHTS = (0.10, 0.10, 0.20, 0.30, 0.30)

    def __init__(self, label=""):
        self.label              = label
        self._finished          = []
        self.total_page_faults  = 0
        self.total_ctx_switches = 0
        self.ai_pred_count      = 0
        self.lru_fallback       = 0
        self.simulation_time    = 0
        self.cpu_busy_ticks     = 0
        self._peak_frame_util   = 0.0   # Peak frame utilization trong quá trình chạy

    def record_arrival(self, process):       pass   # hook for future use
    def record_finish(self, p):              self._finished.append(p)
    def record_page_fault(self):             self.total_page_faults += 1
    def record_context_switch(self):         self.total_ctx_switches += 1
    def record_frame_utilization(self, ram):
        """Gọi sau mỗi lần schedule để cập nhật peak utilization."""
        current = ram.utilization
        if current > self._peak_frame_util:
            self._peak_frame_util = current

    def record_prediction(self, used_ai):
        if used_ai: self.ai_pred_count += 1
        else:       self.lru_fallback  += 1

    def compute(self, ram) -> Metrics:
        if not self._finished:
            return Metrics(label=self.label)

        n          = len(self._finished)
        total_refs = sum(p.page_references + p.page_faults for p in self._finished)

        return Metrics(
            label                  = self.label,
            avg_waiting_time       = sum(p.waiting_time    for p in self._finished) / n,
            avg_turnaround_time    = sum(p.turnaround_time for p in self._finished) / n,
            avg_response_time      = sum(p.response_time   for p in self._finished) / n,
            total_context_switches = self.total_ctx_switches,
            cpu_utilization        = (self.cpu_busy_ticks / self.simulation_time * 100)
                                     if self.simulation_time else 0,
            throughput             = n / self.simulation_time if self.simulation_time else 0,
            total_page_faults      = self.total_page_faults,
            page_fault_rate        = self.total_page_faults / total_refs if total_refs else 0,
            frame_utilization      = self._peak_frame_util * 100,  # Peak trong quá trình chạy
            ai_prediction_count    = self.ai_pred_count,
            lru_fallback_count     = self.lru_fallback,
            simulation_time        = self.simulation_time,
        )

    @staticmethod
    def composite_score(base: Metrics, ai: Metrics) -> float:
        w_wait, w_resp, w_cs, w_pf, w_sim = PerformanceMonitor.WEIGHTS
        def ratio(b, a):
            if a == 0: return 1.0
            return b / a
        return round(
            w_wait * ratio(base.avg_waiting_time,       ai.avg_waiting_time) +
            w_resp * ratio(base.avg_response_time,      ai.avg_response_time) +
            w_cs   * ratio(base.total_context_switches, ai.total_context_switches) +
            w_pf   * ratio(base.page_fault_rate,        ai.page_fault_rate) +
            w_sim  * ratio(base.simulation_time,        ai.simulation_time),
            4
        )

    def print_metrics(self, m: Metrics):
        w = 44
        print(f"\n{'='*w}")
        print(f"  {m.label}")
        print(f"{'='*w}")
        print(f"  Avg Waiting Time     : {m.avg_waiting_time:.1f} ticks")
        print(f"  Avg Turnaround Time  : {m.avg_turnaround_time:.1f} ticks")
        print(f"  Avg Response Time    : {m.avg_response_time:.1f} ticks")
        print(f"  Context Switches     : {m.total_context_switches}")
        print(f"  CPU Utilization      : {m.cpu_utilization:.1f} %")
        print(f"  Throughput           : {m.throughput:.4f} jobs/tick")
        print(f"  Page Fault Rate      : {m.page_fault_rate:.4f}")
        print(f"  Total Page Faults    : {m.total_page_faults}")
        print(f"  Frame Utilization    : {m.frame_utilization:.1f} %")
        print(f"  Simulation Time      : {m.simulation_time} ticks")
        if m.ai_prediction_count + m.lru_fallback_count > 0:
            total = m.ai_prediction_count + m.lru_fallback_count
            print(f"  AI Eviction Decisions: {m.ai_prediction_count}/{total} "
                  f"({m.ai_prediction_count/total*100:.0f}%)")
            print(f"  LRU Fallback Rate    : {m.lru_fallback_count}/{total} "
                  f"({m.lru_fallback_count/total*100:.0f}%)")
