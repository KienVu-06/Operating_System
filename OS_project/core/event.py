from dataclasses import dataclass, field
from enum import Enum, auto


class EventType(Enum):
    PROCESS_ARRIVE = auto()
    CPU_BURST_END  = auto()
    PAGE_FAULT     = auto()
    PAGE_LOADED    = auto()     # page fault resolved, process back to ready
    PROCESS_FINISH = auto()
    CPU_IDLE_END   = auto()     # penalty idle period over, resume scheduling


@dataclass(order=True)
class Event:
    time:    int
    etype:   EventType = field(compare=False)
    process: object    = field(compare=False)
