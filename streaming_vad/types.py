"""
Type definitions and dataclasses for streaming-vad-transcriber.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any
import numpy as np


class AudioState(str, Enum):
    SILENCE = "SILENCE"
    SPEECH = "SPEECH"
    POSSIBLE_ONSET = "POSSIBLE_ONSET"
    POSSIBLE_OFFSET = "POSSIBLE_OFFSET"


class EndpointTrigger(str, Enum):
    NONE = "NONE"
    SPEECH_START = "SPEECH_START"
    SPEECH_END = "SPEECH_END"
    MAX_DURATION_EXCEEDED = "MAX_DURATION_EXCEEDED"


@dataclass
class AudioChunk:
    """Represents a discrete audio frame in a streaming pipeline."""
    sample_rate: int
    samples: np.ndarray  # 1D float32 array in range [-1.0, 1.0]
    chunk_index: int
    timestamp_ms: float

    @property
    def duration_ms(self) -> float:
        return (len(self.samples) / self.sample_rate) * 1000.0


@dataclass
class AcousticFeatures:
    """Acoustic features computed per frame."""
    rms_energy: float
    spectral_centroid: float
    zero_crossing_rate: float
    snr_db: float
    is_voiced_heuristic: bool


@dataclass
class VADDecision:
    """Frame-level decision emitted by the VAD state machine."""
    chunk_index: int
    timestamp_ms: float
    state: AudioState
    trigger: EndpointTrigger
    speech_probability: float
    energy_db: float
    noise_floor_db: float
    hangover_remaining_ms: float
    buffered_speech_duration_ms: float


@dataclass
class SpeechSegment:
    """An endpointed continuous speech segment dispatched for ASR transcription."""
    segment_id: str
    start_timestamp_ms: float
    end_timestamp_ms: float
    duration_ms: float
    audio_samples: np.ndarray
    sample_rate: int
    num_frames: int
    confidence: float
