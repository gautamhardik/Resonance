# Voice-Cloning_TL

## Week 1: Audio basics

**Implemented**
- `audio_analysis/analyze.py`: loads a `.wav`, plots the waveform, FFT and Mel-spectrogram,
  and compares two voices (median pitch and spectral centroid)

**Libraries:** librosa, matplotlib, NumPy, soundfile

**How to run**

    pip install -r requirements.txt
    python audio_analysis/analyze.py --demo
    python audio_analysis/analyze.py --audio path/to/any_clip.wav
    python audio_analysis/analyze.py --compare clip_a.wav clip_b.wav

**Results**
- `docs/Analysis.png`: waveform, FFT and Mel-spectrogram of one speaker (clip `5703-47212-0000`,
  LibriSpeech example audio bundled with librosa). The FFT peak near 80 Hz is the speaker's
  pitch, with a second peak near 160 Hz (its first overtone).
- `docs/Voice_comparison.png`: Mel-spectrograms of two different speakers side by side.
  Median pitch was about 79 Hz for the first speaker and 145 Hz for the second, and the
  second speaker's harmonic stripes are spaced further apart.

All plots come from librosa's example speech.

**Learnings:** a waveform shows loudness over time, the FFT shows which frequencies are
present, and a Mel-spectrogram shows how those frequencies change over time on a scale close
to human hearing. Pitch and timbre differ visibly between two voices.
