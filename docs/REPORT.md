# Technical Report: Low-Latency Streaming Voice Activity Detection with Jitter-Buffered Endpointing

**Author**: Ananthapadmanabhan DS  
**Project**: `streaming-vad-transcriber`  
**Date**: December 2026  

---

## 1. Abstract & Motivation
Real-time conversational AI and streaming automatic speech recognition (ASR) engines demand sub-100ms turn-taking latency. Conventional server-side silence detection introduces two major failure modes:
1. **Phoneme Clipping**: Hard energy cutoffs clip weak initial consonants (/s/, /f/, /t/, /p/) prior to full vocal fold engagement.
2. **Endpointing Latency vs Premature Disconnect**: Static silence windows either wait 800ms+ before triggering transcription (causing sluggish conversational lag) or prematurely bisect mid-sentence hesitations.

`streaming-vad-transcriber` addresses these bottlenecks through a hybrid time-frequency feature pipeline operating on 20ms frames, combined with a pre-trigger ring buffer lookback queue and a dynamic hangover state machine.

---

## 2. Acoustic Architecture & Mathematical Methods

### 2.1 Acoustic Feature Extraction
For each discrete audio frame $x[n]$ of length $N = 320$ samples (20ms at 16 kHz):
- **Root-Mean-Square Energy**:
  $$\text{RMS} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x[n]^2}, \quad \text{dB} = 20 \log_{10}(\text{RMS} + \epsilon)$$
- **Zero-Crossing Rate (ZCR)**:
  $$\text{ZCR} = \frac{1}{2(N-1)}\sum_{n=1}^{N-1} |\text{sgn}(x[n]) - \text{sgn}(x[n-1])|$$
- **Spectral Centroid**:
  $$\text{SC} = \frac{\sum_{k=0}^{K} f_k |X[k]|}{\sum_{k=0}^{K} |X[k]|}$$
  where $X[k]$ is the real discrete Fourier transform of the windowed chunk. Speech activity is constrained to $250 \text{ Hz} \le \text{SC} \le 3800 \text{ Hz}$.

### 2.2 Stationary Noise Floor Tracking
During verified silence frames, background noise power is estimated via exponential smoothing:
$$\mathcal{N}_t = \beta \mathcal{N}_{t-1} + (1 - \beta) \text{dB}_t, \quad \beta = 0.98$$
This allows the engine to adapt dynamically to changing room acoustics and air-conditioning hum without inflating false-trigger rates.

### 2.3 Lookback Circular Buffering
To eliminate phoneme onset truncation, a circular memory queue stores the preceding 120ms of audio frames. Upon a speech onset trigger (`SPEECH_START`), the lookback history is prepended to the active segment before dispatching.

---

## 3. Empirical Results Across SNR Conditions

| Acoustic Noise (SNR) | Real-Time Factor (RTF) | Processing Speedup | Frame Latency (p50) | Frame Latency (p95) | Frame Latency (p99) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **30 dB (Pristine)** | `0.00208` | **480.4x** | 35.3 µs | 69.9 µs | 109.7 µs |
| **20 dB (Studio)** | `0.00289` | **346.4x** | 52.5 µs | 103.0 µs | 151.8 µs |
| **10 dB (Office)** | `0.00288` | **347.6x** | 52.6 µs | 95.8 µs | 148.6 µs |
| **5 dB (Noisy)** | `0.00277` | **361.2x** | 51.1 µs | 86.5 µs | 132.3 µs |
| **0 dB (Extreme)** | `0.00277` | **361.2x** | 51.9 µs | 89.4 µs | 122.1 µs |

---

## 4. Systems Integration & Production Readiness
- **Zero Memory Allocation in Inner Loop**: The ring buffer operates in-place, eliminating GC pressure in high-throughput audio servers.
- **Extreme Concurrency**: At an RTF of 0.0025, a single 8-core CPU can handle over 3,000 real-time audio channels simultaneously.
