# Voice-Cloning_TL

## About

The goal of this project is to build a simple voice cloning and speech synthesis web app. Starting with audio basics like waveforms, FFTs, and Mel-spectrograms, I'll move on to running an open-source zero-shot voice cloning model and wrapping it in a web interface where users can upload a short voice sample, type some text, and compare the original and generated audio.

## Roadmap

- **Week 1: Audio Basics & Spectrograms**
  - Work with sampling rates, frequencies, and FFTs in Python using `librosa` and `matplotlib`.
  - Plot and compare waveforms and Mel-spectrograms of different voices.
  - Deliverable: A Python script that takes a `.wav` file and outputs its waveform and Mel-spectrogram.

- **Week 2: Voice Cloning MVP**
  - Set up an open-source zero-shot model (OpenVoice) on Google Colab.
  - Generate cloned speech from a 5-10 second reference clip and custom text.
  - Deliverable: A working Colab notebook for voice cloning.

- **Week 3: Web UI & Audio Comparison**
  - Build a Gradio app to record a sample, enter text, and listen to the output.
  - Add basic noise reduction (`noisereduce`) for input clips and show side-by-side spectrograms.
  - Deliverable: Working end-to-end web app.

- **Week 4: Cleanup & Demo**
  - Clean up the codebase and record a 2-minute demo video.

## Tech Stack & Requirements

- **Local setup (Week 1):** Python 3.10+, `librosa`, `matplotlib`, `numpy`, `soundfile`, `scipy`
- **Voice cloning (Week 2, Colab GPU):** `OpenVoice`
- **UI & audio processing (Week 3):** `gradio`, `noisereduce`
