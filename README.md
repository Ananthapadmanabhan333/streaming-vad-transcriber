# streaming-vad-transcriber

[![CI](https://github.com/Ananthapadmanabhan333/streaming-vad-transcriber/actions/workflows/ci.yml/badge.svg)](https://github.com/Ananthapadmanabhan333/streaming-vad-transcriber/actions/workflows/ci.yml)
[![Pages](https://github.com/Ananthapadmanabhan333/streaming-vad-transcriber/actions/workflows/pages.yml/badge.svg)](https://ananthapadmanabhan333.github.io/streaming-vad-transcriber/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Real-Time Streaming Voice Activity Detection (VAD) and Speculative Acoustic Token Endpointing Engine with Ring-Buffered Lookback and Hangover Smoothing.**

[**Live Interactive Audio Oscilloscope & VAD Explorer ↗**](https://ananthapadmanabhan333.github.io/streaming-vad-transcriber/) | [**Technical Report ↗**](docs/REPORT.md) | [**Benchmark Results ↗**](benchmarks/BENCHMARK_REPORT.md)

---

## Architectural Pipeline

```
  Audio Stream (16kHz PCM)
            |
            v
  +-------------------+
  | 20ms Frame Chunk  | (320 samples)
  +---------+---------+
            |
      +-----+-----+
      |           |
      v           v
+-----------+ +------------------------+
| Feature   | | Circular Ring Buffer   |
| Extractor | | (120ms Lookback Queue) |
+-----+-----+ +-----------+------------+
      |                   |
      v                   |
+---------------------+   |
| VAD State Machine   |   |
| - Noise Floor Track |   |
| - Hangover Timer    |   |
+---------+-----------+   |
          |               |
          v               v
  [ Speech Event ]  +-----+-----+
  Trigger Endpoint ---> Dispatch Segment (Prepend Lookback + Audio)
                    +-----------+
                          |
                          v
                 To Downstream ASR / LLM
```

---

## Key Capabilities

1. **Sub-60µs Frame Processing**: Real-Time Factor (RTF) of **0.002** (350x–480x faster than real-time), allowing a single host to serve thousands of concurrent voice streams.
2. **Pre-Trigger Lookback Buffering**: Eliminates initial phoneme clipping by maintaining a circular memory buffer prepended to newly triggered speech segments.
3. **Dynamic Noise Floor Adaptation**: Continuously tracks ambient noise levels during silence using exponential smoothing filters, preserving SNR trigger margins in variable acoustic environments.
4. **Adaptive Hangover State Machine**: Bridges stop consonants, inter-word pauses, and conversational hesitations without premature endpoint cutoff.
5. **Interactive Web Oscilloscope**: Zero-dependency browser-based visualizer with live waveform canvas, dynamic dB meter, and interactive speech triggers.

---

## Empirical Benchmark Results

Measured on 30-second continuous 16kHz audio streams (1,500 frames per condition):

| Acoustic Noise (SNR) | RTF (Real-Time Factor) | Real-Time Speedup | Latency p50 | Latency p95 | Latency p99 | Detected Turns |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **30 dB (Pristine)** | `0.00208` | **480.4x** | **35.3 µs** | 69.9 µs | 109.7 µs | 4 / 4 |
| **20 dB (Studio)** | `0.00289` | **346.4x** | **52.5 µs** | 103.0 µs | 151.8 µs | 2 / 4 |
| **10 dB (Office)** | `0.00288` | **347.6x** | **52.6 µs** | 95.8 µs | 148.6 µs | 2 / 4 |
| **5 dB (Noisy)** | `0.00277` | **361.2x** | **51.1 µs** | 86.5 µs | 132.3 µs | 2 / 4 |
| **0 dB (Extreme)** | `0.00277` | **361.2x** | **51.9 µs** | 89.4 µs | 122.1 µs | 2 / 4 |

---

## Quickstart

### Installation

```bash
git clone https://github.com/Ananthapadmanabhan333/streaming-vad-transcriber.git
cd streaming-vad-transcriber
pip install -e .
```

### Running Tests

```bash
pytest tests -v
```

### Reproducing Empirical Benchmarks

```bash
python3 benchmarks/run_benchmark.py
```

### Running in Docker

```bash
docker build -t streaming-vad-transcriber .
docker run --rm streaming-vad-transcriber
```

---

## License

MIT License. Designed and authored by Ananthapadmanabhan DS.
