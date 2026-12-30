"""
Vectorized acoustic feature extraction for streaming audio frames.
Computes RMS energy, dB scale, Spectral Centroid, and Zero-Crossing Rate (ZCR).
"""

import numpy as np
from .types import AudioChunk, AcousticFeatures
from .interfaces import FeatureExtractorProtocol


class AcousticFeatureExtractor(FeatureExtractorProtocol):
    """
    Computes low-latency time-domain and spectral features from audio frames.
    """
    def __init__(self, sample_rate: int = 16000, eps: float = 1e-9):
        self.sample_rate = sample_rate
        self.eps = eps

    def extract(self, chunk: AudioChunk) -> AcousticFeatures:
        samples = chunk.samples
        n_samples = len(samples)
        if n_samples == 0:
            return AcousticFeatures(
                rms_energy=0.0,
                spectral_centroid=0.0,
                zero_crossing_rate=0.0,
                snr_db=-100.0,
                is_voiced_heuristic=False
            )

        # 1. Root-Mean-Square (RMS) Energy
        rms = float(np.sqrt(np.mean(samples ** 2) + self.eps))

        # 2. Zero Crossing Rate (ZCR)
        # Normalized fraction of sign changes
        zero_crossings = np.sum(np.abs(np.diff(np.signbit(samples))))
        zcr = float(zero_crossings / (n_samples - 1)) if n_samples > 1 else 0.0

        # 3. Spectral Centroid via FFT
        # Compute real FFT magnitude
        fft_mag = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / self.sample_rate)
        
        sum_mag = np.sum(fft_mag)
        if sum_mag > self.eps:
            spectral_centroid = float(np.sum(freqs * fft_mag) / sum_mag)
        else:
            spectral_centroid = 0.0

        # Heuristic speech band check: 250 Hz - 3800 Hz
        is_speech_spectrum = (250.0 <= spectral_centroid <= 3800.0)
        is_voiced = is_speech_spectrum and (rms > 0.005)

        return AcousticFeatures(
            rms_energy=rms,
            spectral_centroid=spectral_centroid,
            zero_crossing_rate=zcr,
            snr_db=float(20.0 * np.log10(rms + self.eps)),
            is_voiced_heuristic=is_voiced
        )
