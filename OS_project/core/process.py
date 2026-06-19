from dataclasses import dataclass, field
from enum import Enum


class ProcessType(Enum):
    CPU_BOUND = "cpu_bound"
    IO_BOUND  = "io_bound"
    BALANCED  = "balanced"


class ProcessState(Enum):
    NEW        = "new"
    READY      = "ready"
    RUNNING    = "running"
    WAITING    = "waiting"      # blocked on page fault
    TERMINATED = "terminated"


@dataclass
class Process:
    pid:             int
    name:            str
    ptype:           ProcessType

    # CPU
    arrival_time:    int
    burst_time:      int        # total CPU ticks needed
    burst_history:   list       # burst durations of previous runs → RF uses this

    # Memory
    num_pages:       int
    page_access_seq: list       # full page access sequence (phase-based working set)

    # Set by allocator before each CPU run
    quantum:         int = 10

    # Runtime
    state:           ProcessState = ProcessState.NEW
    remaining_burst: int = 0
    current_page_idx: int = 0   # pointer into page_access_seq
    preempt_count:   int = 0

    # Timing
    start_time:      int = -1
    finish_time:     int = -1
    page_fault_ticks: int = 0   # cumulative ticks lost waiting for pages to load

    # Metrics
    waiting_time:    int = 0
    turnaround_time: int = 0
    response_time:   int = 0
    context_switches: int = 0
    page_faults:     int = 0
    page_references: int = 0

    def init_runtime(self):
        self.remaining_burst = self.burst_time
        # State remains NEW until PROCESS_ARRIVE event

    def record_finish(self, tick):
        self.finish_time     = tick
        self.state           = ProcessState.TERMINATED
        self.turnaround_time = tick - self.arrival_time
        # Waiting time = total elapsed time - actual CPU time - time spent waiting on page loads
        self.waiting_time    = self.turnaround_time - self.burst_time - self.page_fault_ticks
        self.response_time   = self.start_time - self.arrival_time
