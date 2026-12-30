"""
Unit tests for StreamingVADEngine.
"""

import numpy as np
import pytest
from streaming_vad.config import VADConfig
from streaming_vad.vad_engine import StreamingVADEngine
from streaming_vad.types import AudioChunk, AudioState, EndpointTrigger


def generate_audio_chunk(
    chunk_index: int,
    is_speech: bool = False,
    sample_rate: int = 16000,
    chunk_size: int = 320
) -> AudioChunk:
    t_start = (chunk_index * chunk_size / sample_rate) * 1000.0
    if is_speech:
        # Synthetic formant-like speech burst: 800 Hz + 1600 Hz harmonic
        t = np.linspace(0, chunk_size / sample_rate, chunk_size, endpoint=False)
        audio = (0.35 * np.sin(2 * np.pi * 800 * t) + 0.2 * np.sin(2 * np.pi * 1600 * t)).astype(np.float32)
    else:
        # Subtle stationary background noise (-55 dB)
        audio = (np.random.normal(0, 0.001, chunk_size)).astype(np.float32)

    return AudioChunk(
        sample_rate=sample_rate,
        samples=audio,
        chunk_index=chunk_index,
        timestamp_ms=t_start
    )


def test_vad_engine_silence_tracking():
    engine = StreamingVADEngine()
    # Feed 10 silence frames
    for i in range(10):
        chunk = generate_audio_chunk(i, is_speech=False)
        decision, segment = engine.process_chunk(chunk)
        assert decision.state == AudioState.SILENCE
        assert decision.trigger == EndpointTrigger.NONE
        assert segment is None


def test_vad_engine_speech_and_endpoint():
    cfg = VADConfig(hangover_ms=60.0, lookback_buffer_ms=40.0, min_speech_duration_ms=50.0)
    engine = StreamingVADEngine(config=cfg)

    # 1. Five silence chunks to establish noise floor
    for i in range(5):
        chunk = generate_audio_chunk(i, is_speech=False)
        dec, seg = engine.process_chunk(chunk)
        assert dec.state == AudioState.SILENCE

    # 2. Ten speech chunks (200ms speech)
    onset_triggered = False
    for i in range(5, 15):
        chunk = generate_audio_chunk(i, is_speech=True)
        dec, seg = engine.process_chunk(chunk)
        if dec.trigger == EndpointTrigger.SPEECH_START:
            onset_triggered = True
        assert dec.state in (AudioState.SPEECH, AudioState.POSSIBLE_OFFSET)

    assert onset_triggered

    # 3. Silence frames until hangover (60ms = 3 chunks) expires
    endpoint_triggered = False
    final_segment = None
    for i in range(15, 25):
        chunk = generate_audio_chunk(i, is_speech=False)
        dec, seg = engine.process_chunk(chunk)
        if dec.trigger == EndpointTrigger.SPEECH_END:
            endpoint_triggered = True
            final_segment = seg
            break

    assert endpoint_triggered
    assert final_segment is not None
    assert final_segment.duration_ms >= 100.0  # includes lookback audio + speech
    assert final_segment.audio_samples is not None
    assert len(final_segment.audio_samples) > 0
