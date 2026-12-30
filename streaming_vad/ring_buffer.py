"""
Ring-buffer audio lookback and smoothing queue.
Maintains a sliding pre-trigger window to prevent clipping phoneme onsets.
"""

import numpy as np
from typing import Optional


class AudioRingBuffer:
    """
    Fixed-capacity circular buffer storing recent float32 audio samples.
    """
    def __init__(self, capacity_samples: int):
        self.capacity = max(1, capacity_samples)
        self.buffer = np.zeros(self.capacity, dtype=np.float32)
        self.head = 0
        self.size = 0

    def append(self, samples: np.ndarray) -> None:
        """Appends 1D audio samples to the ring buffer."""
        n = len(samples)
        if n == 0:
            return
        
        if n >= self.capacity:
            # Overwrite entire buffer with the most recent slice
            self.buffer[:] = samples[-self.capacity:]
            self.head = 0
            self.size = self.capacity
            return

        # Circular write
        end_idx = (self.head + n) % self.capacity
        if self.head + n <= self.capacity:
            self.buffer[self.head:self.head + n] = samples
        else:
            first_part = self.capacity - self.head
            self.buffer[self.head:] = samples[:first_part]
            self.buffer[:end_idx] = samples[first_part:]

        self.head = end_idx
        self.size = min(self.capacity, self.size + n)

    def get_recent(self, num_samples: Optional[int] = None) -> np.ndarray:
        """Returns the most recent num_samples in chronological order."""
        if self.size == 0:
            return np.array([], dtype=np.float32)

        n = min(self.size, num_samples) if num_samples is not None else self.size
        
        start_idx = (self.head - n) % self.capacity
        if start_idx + n <= self.capacity:
            return self.buffer[start_idx:start_idx + n].copy()
        else:
            part1 = self.buffer[start_idx:]
            part2 = self.buffer[:(start_idx + n) % self.capacity]
            return np.concatenate([part1, part2])

    def clear(self) -> None:
        """Reset buffer state."""
        self.head = 0
        self.size = 0
        self.buffer.fill(0)
