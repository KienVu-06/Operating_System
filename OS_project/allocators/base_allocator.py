from abc import ABC, abstractmethod


class BaseAllocator(ABC):

    @abstractmethod
    def allocate_cpu(self, ready_queue, current_time) -> object:
        """Pick next process from ready_queue, set its quantum, return it."""

    @abstractmethod
    def handle_page_fault(self, process, page_id, ram, current_time) -> int:
        """Decide which frame to evict. Returns frame_id."""
