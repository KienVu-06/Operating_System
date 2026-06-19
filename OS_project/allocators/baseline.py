from .base_allocator import BaseAllocator

FIXED_QUANTUM = 10


class BaselineAllocator(BaseAllocator):
    """
    CPU : Round Robin with fixed quantum.
    RAM : LRU page replacement.
    """

    def allocate_cpu(self, ready_queue, current_time):
        process = ready_queue.pop(0)    # FIFO — pure Round Robin
        process.quantum = FIXED_QUANTUM
        return process

    def handle_page_fault(self, process, page_id, ram, current_time=0):
        return ram.evict_lru()
