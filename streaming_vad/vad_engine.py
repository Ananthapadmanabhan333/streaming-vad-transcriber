"""
Real-time streaming Voice Activity Detection (VAD) and Speculative Endpointing Engine.
Maintains state machine, dynamic noise floor estimation, lookback buffers, and hangover timers.
"""

import time
import uuid
import numpy as np
from typing import Tuple, Optional, List

from .types import AudioState, EndpointTrigger, AudioChunk, VADDecision, SpeechSegment, AcousticFeatures
from .config import VADConfig
from .features import AcousticFeatureExtractor
from .ring_buffer import AudioRingBuffer
from .interfaces import VADEngineProtocol


class StreamingVADEngine(VADEngineProtocol):
    """
    Streaming multi-feature Voice Activity Detector with zero-latency lookback and hangover smoothing.
    """
    def __init__(self, config: Optional[VADConfig] = None):
        self.config = config or VADConfig()
        self.extractor = AcousticFeatureExtractor(sample_rate=self.config.sample_rate)
        
        # Ring buffer for lookback (prepended to speech onsets)
        lookback_samples = int((self.config.lookback_buffer_ms / 1000.0) * self.config.sample_rate)
        self.lookback_buffer = AudioRingBuffer(capacity_samples=max(1, lookback_samples))

        # State machine tracking
        self.state = AudioState.SILENCE
        self.noise_floor_db = self.config.initial_noise_floor_db
        self.hangover_remaining_ms = 0.0
        
        # Active speech segment accumulator
        self.active_speech_samples: List[np.ndarray] = []
        self.segment_start_timestamp_ms: float = 0.0
        self.speech_chunks_count: int = 0
        self.total_processed_chunks: int = 0
        self.total_speech_segments_emitted: int = 0

    def process_chunk(self, chunk: AudioChunk) -> Tuple[VADDecision, Optional[SpeechSegment]]:
        """
        Processes a single audio chunk (e.g. 20ms) and returns (VADDecision, Optional[SpeechSegment]).
        """
        self.total_processed_chunks += 1
        chunk_duration_ms = chunk.duration_ms

        # 1. Extract acoustic features
        features = self.extractor.extract(chunk)
        current_db = features.snr_db

        # 2. Check frame-level speech activity heuristic
        # Must exceed adaptive noise floor by configured margin AND fall within spectral centroid range
        spectral_ok = (self.config.spectral_centroid_min_hz <= features.spectral_centroid <= self.config.spectral_centroid_max_hz)
        energy_margin = current_db - self.noise_floor_db
        is_speech_frame = (energy_margin >= self.config.speech_threshold_db_above_noise) and spectral_ok

        # Compute continuous speech probability
        # Sigmoid-like scaling over energy margin
        speech_prob = 1.0 / (1.0 + np.exp(-0.3 * (energy_margin - self.config.speech_threshold_db_above_noise)))
        if not spectral_ok:
            speech_prob *= 0.5

        trigger = EndpointTrigger.NONE
        emitted_segment: Optional[SpeechSegment] = None

        # 3. State Machine Transitions
        if self.state == AudioState.SILENCE:
            # Stationary noise floor tracking during silence
            decay = self.config.noise_floor_decay
            self.noise_floor_db = decay * self.noise_floor_db + (1.0 - decay) * current_db
            # Cap noise floor at reasonable limits
            self.noise_floor_db = float(np.clip(self.noise_floor_db, -80.0, -20.0))

            if is_speech_frame:
                # Speech Onset Triggered!
                self.state = AudioState.SPEECH
                trigger = EndpointTrigger.SPEECH_START
                self.segment_start_timestamp_ms = max(0.0, chunk.timestamp_ms - self.config.lookback_buffer_ms)
                self.speech_chunks_count = 1
                self.hangover_remaining_ms = self.config.hangover_ms

                # Prepend pre-trigger lookback audio to preserve phoneme onset
                lookback_audio = self.lookback_buffer.get_recent()
                self.active_speech_samples = [lookback_audio, chunk.samples.copy()]
            else:
                # Store silence frame in lookback ring buffer
                self.lookback_buffer.append(chunk.samples)

        elif self.state == AudioState.SPEECH:
            self.speech_chunks_count += 1
            self.active_speech_samples.append(chunk.samples.copy())
            current_active_duration = (self.speech_chunks_count * chunk_duration_ms) + self.config.lookback_buffer_ms

            if is_speech_frame:
                # Reset hangover timer
                self.hangover_remaining_ms = self.config.hangover_ms
            else:
                # Frame went silent: begin hangover decay
                self.state = AudioState.POSSIBLE_OFFSET
                self.hangover_remaining_ms = max(0.0, self.config.hangover_ms - chunk_duration_ms)

            # Check maximum duration guardrail
            if current_active_duration >= self.config.max_speech_duration_ms:
                trigger = EndpointTrigger.MAX_DURATION_EXCEEDED
                emitted_segment = self._finalize_segment(chunk.timestamp_ms + chunk_duration_ms)
                self.state = AudioState.SILENCE
                self.lookback_buffer.clear()

        elif self.state == AudioState.POSSIBLE_OFFSET:
            self.speech_chunks_count += 1
            self.active_speech_samples.append(chunk.samples.copy())
            current_active_duration = (self.speech_chunks_count * chunk_duration_ms) + self.config.lookback_buffer_ms

            if is_speech_frame:
                # Speech resumed before hangover expired: revert to SPEECH
                self.state = AudioState.SPEECH
                self.hangover_remaining_ms = self.config.hangover_ms
            else:
                self.hangover_remaining_ms = max(0.0, self.hangover_remaining_ms - chunk_duration_ms)
                if self.hangover_remaining_ms <= 0.0 or current_active_duration >= self.config.max_speech_duration_ms:
                    # Hangover expired -> SPEECH_END endpoint triggered!
                    trigger = EndpointTrigger.SPEECH_END
                    emitted_segment = self._finalize_segment(chunk.timestamp_ms + chunk_duration_ms)
                    self.state = AudioState.SILENCE
                    self.lookback_buffer.clear()

        buffered_duration = float(sum(len(s) for s in self.active_speech_samples) / self.config.sample_rate * 1000.0)

        decision = VADDecision(
            chunk_index=chunk.chunk_index,
            timestamp_ms=chunk.timestamp_ms,
            state=self.state,
            trigger=trigger,
            speech_probability=float(speech_prob),
            energy_db=float(current_db),
            noise_floor_db=float(self.noise_floor_db),
            hangover_remaining_ms=float(self.hangover_remaining_ms),
            buffered_speech_duration_ms=buffered_duration
        )

        return decision, emitted_segment

    def _finalize_segment(self, end_timestamp_ms: float) -> Optional[SpeechSegment]:
        """Concatenates active speech frames and emits a SpeechSegment if min duration met."""
        if not self.active_speech_samples:
            return None

        audio_data = np.concatenate(self.active_speech_samples)
        total_samples = len(audio_data)
        duration_ms = (total_samples / self.config.sample_rate) * 1000.0

        self.active_speech_samples = []

        if duration_ms < self.config.min_speech_duration_ms:
            # Suppress transient noise spike
            return None

        self.total_speech_segments_emitted += 1
        seg_id = f"speech_seg_{self.total_speech_segments_emitted}_{uuid.uuid4().hex[:6]}"

        return SpeechSegment(
            segment_id=seg_id,
            start_timestamp_ms=float(self.segment_start_timestamp_ms),
            end_timestamp_ms=float(end_timestamp_ms),
            duration_ms=float(duration_ms),
            audio_samples=audio_data,
            sample_rate=self.config.sample_rate,
            num_frames=self.speech_chunks_count,
            confidence=0.92
        )

    def reset(self) -> None:
        """Reset internal engine state and buffers."""
        self.state = AudioState.SILENCE
        self.noise_floor_db = self.config.initial_noise_floor_db
        self.hangover_remaining_ms = 0.0
        self.active_speech_samples = []
        self.lookback_buffer.clear()
        self.speech_chunks_count = 0
