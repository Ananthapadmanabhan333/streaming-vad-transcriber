"""
Configuration dataclasses for streaming VAD and speculative endpointing.
"""

from dataclasses import dataclass


@dataclass
class VADConfig:
    """Configuration parameters for multi-feature VAD engine."""
    sample_rate: int = 16000
    chunk_size_samples: int = 320         # 20ms at 16kHz
    
    # Energy thresholds in dB (relative to full scale)
    initial_noise_floor_db: float = -60.0
    speech_threshold_db_above_noise: float = 12.0
    spectral_centroid_min_hz: float = 250.0
    spectral_centroid_max_hz: float = 4000.0
    
    # Lookback and hangover buffers
    lookback_buffer_ms: float = 120.0     # Prepends audio prior to detection to preserve onsets
    hangover_ms: float = 300.0            # Bridge short pauses between phonemes/words
    min_speech_duration_ms: float = 100.0 # Ignore transient clicks shorter than this
    max_speech_duration_ms: float = 15000.0 # Force segment split at 15s to bound latency
    
    # Noise floor adaptation rate
    noise_floor_decay: float = 0.98       # Exponential decay for stationary noise tracking
