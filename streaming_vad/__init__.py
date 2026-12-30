"""
streaming-vad-transcriber: Real-time streaming Voice Activity Detection & Endpointing Engine.
"""

from .types import AudioState, EndpointTrigger, AudioChunk, AcousticFeatures, VADDecision, SpeechSegment
from .config import VADConfig

__version__ = "0.1.0"
__all__ = [
    "AudioState",
    "EndpointTrigger",
    "AudioChunk",
    "AcousticFeatures",
    "VADDecision",
    "SpeechSegment",
    "VADConfig",
]
