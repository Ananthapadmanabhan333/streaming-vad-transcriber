"""
Unit tests for AcousticFeatureExtractor.
"""

import numpy as np
import pytest
from streaming_vad.features import AcousticFeatureExtractor
from streaming_vad.types import AudioChunk


def test_feature_extraction_silence():
    extractor = AcousticFeatureExtractor(sample_rate=16000)
    samples = np.zeros(320, dtype=np.float32)
    chunk = AudioChunk(sample_rate=16000, samples=samples, chunk_index=0, timestamp_ms=0.0)

    feats = extractor.extract(chunk)
    assert feats.rms_energy < 1e-4
    assert feats.snr_db < -80.0
    assert not feats.is_voiced_heuristic


def test_feature_extraction_pure_tone():
    extractor = AcousticFeatureExtractor(sample_rate=16000)
    # Generate 1000 Hz sine wave
    t = np.linspace(0, 0.02, 320, endpoint=False)
    samples = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    chunk = AudioChunk(sample_rate=16000, samples=samples, chunk_index=1, timestamp_ms=20.0)

    feats = extractor.extract(chunk)
    assert 0.30 <= feats.rms_energy <= 0.40
    # Spectral centroid should be close to 1000 Hz
    assert 900.0 <= feats.spectral_centroid <= 1100.0
    assert feats.is_voiced_heuristic
