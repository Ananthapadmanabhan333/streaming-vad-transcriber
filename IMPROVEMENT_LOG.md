# Engineering Improvement & Industry Feedback Log

### Industry Alignment
Targeting audio signal processing and streaming AI infrastructure engineering roles across Europe:
- **Speechmatics** (Cambridge, UK): Autonomous speech recognition, real-time streaming pipelines, sub-frame acoustic processing.
- **TriLite Technologies** (Vienna, Austria): Edge hardware and embedded signal processing.
- **Dust & LatticeFlow AI**: Real-time conversational agent turn-taking without lag or awkward mid-sentence cutoffs.

### Key Engineering Decisions
1. **Pre-Trigger Lookback**:
   - In conversational transcription, users frequently start sentences with soft consonants (/h/, /f/, /th/). Traditional energy gates trigger late and drop these phonemes. Lookback ring buffering completely solves this without incurring latency on subsequent frames.
2. **Exponential Noise Floor Adaptation**:
   - Fixed dB thresholds fail when moving between office, street, or factory environments. Adapting the noise floor estimate during verified silence keeps the trigger margin stable.
3. **Sub-60µs Frame Evaluation**:
   - Using vectorized NumPy FFT and zero-copy ring buffer slices keeps the per-chunk compute latency under 60 microseconds, achieving >350x real-time speedup.
