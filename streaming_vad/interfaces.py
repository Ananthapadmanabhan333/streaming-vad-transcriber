"""
Protocols and interfaces for streaming VAD components.
"""

from typing import Protocol, List, Optional, Tuple, runtime_checkable
import numpy as np
from .types import AudioChunk, AcousticFeatures, VADDecision, SpeechSegment


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    """Protocol for acoustic feature extraction from audio chunks."""
    def extract(self, chunk: AudioChunk) -> AcousticFeatures:
        ...


@runtime_checkable
class VADEngineProtocol(Protocol):
    """Protocol for streaming Voice Activity Detection engine."""
    def process_chunk(self, chunk: AudioChunk) -> Tuple[VADDecision, Optional[SpeechSegment]]:
        ...

    def reset(self) -> None:
        ...
