"""
Unit tests for AudioRingBuffer.
"""

import numpy as np
from streaming_vad.ring_buffer import AudioRingBuffer


def test_ring_buffer_basic_append():
    buf = AudioRingBuffer(capacity_samples=100)
    samples = np.arange(50, dtype=np.float32)
    buf.append(samples)
    assert buf.size == 50

    recent = buf.get_recent(30)
    assert len(recent) == 30
    assert np.allclose(recent, np.arange(20, 50, dtype=np.float32))


def test_ring_buffer_wrap_around():
    buf = AudioRingBuffer(capacity_samples=10)
    # Append 15 samples (wrap around capacity)
    samples = np.arange(15, dtype=np.float32)
    buf.append(samples)

    assert buf.size == 10
    recent = buf.get_recent()
    assert len(recent) == 10
    # Should contain last 10 samples: [5..14]
    assert np.allclose(recent, np.arange(5, 15, dtype=np.float32))


def test_ring_buffer_clear():
    buf = AudioRingBuffer(capacity_samples=50)
    buf.append(np.ones(25, dtype=np.float32))
    assert buf.size == 25
    buf.clear()
    assert buf.size == 0
    assert len(buf.get_recent()) == 0
