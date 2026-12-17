# Short Notes — Voice Cloning & Speech Synthesis Studio

## 1. Tools Used

- **Platform & Hardware:** Google Colab with a free T4 GPU.
- **Voice Cloning Model:** `coqui-tts` (XTTS-v2 multilingual zero-shot voice cloning).
- **Audio & DSP Libraries:** `librosa`, `scipy` (Welch PSD / DCT), `soundfile`, `noisereduce`, `matplotlib`, `numpy`, `pandas`.
- **Intelligibility Evaluation:** `transformers` (`openai/whisper-small`) for automatic transcription and Word Error Rate (WER).
- **Web Interface:** `gradio` (5-tab interactive studio).
- **Version Control:** Git and GitHub.
- **AI Assistants:** **Claude** and **Antigravity** were used honestly to help structure the notebook, debug package and experiment issues, and draft documentation. Every step of the code and evaluation logic was reviewed so I can explain it in the live demo.

---

## 2. What Broke and How It Was Fixed

1. **`transformers` version error (`NoneType` has no attribute `get_seq_length`)**
   - **What broke:** Installing the latest `transformers` broke XTTS-v2 during inference with an attribute error (`NoneType` has no attribute `get_seq_length`).
   - **How it was fixed:** Pinned `transformers==4.57.6` in Cell 1 of the notebook and in `requirements.txt`.

2. **A biased first experiment**
   - **What broke:** In the initial experiment design, cloned outputs from a noise-cleaned sample were compared against the *cleaned* sample itself, giving noise cleaning an unfair advantage.
   - **How it was fixed:** Changed the reference target to always be the **untouched** original recording, and added a **Held-Out Test** tab that tests against real CMU ARCTIC `slt` recordings of brand-new sentences not present in `slt_sample.wav`. That fair comparison showed noise cleaning actually reduced held-out speaker similarity from **0.66** (cleaning off) to **0.435** (cleaning on).

3. **Pitch jump on questions**
   - **What broke:** Cloning question sentences caused the generated voice's pitch to jump by about **17%**, making it sound much less like the original speaker.
   - **How it was fixed:** Tested prompt styles and sampling temperatures, and settled on **plain statements (10–15 words)** and **temperature `0.3`** as the default settings.

4. **CUDA GPU crash in Colab**
   - **What broke:** Pushing extreme inputs or temperatures below `0.3` triggered a CUDA crash in Colab, after which every tab failed until the runtime was reset.
   - **How it was fixed:** Set the Gradio temperature slider minimum to `0.3`, added CUDA error detection that prints a clear restart instruction (`Runtime > Restart session` then `Runtime > Run all`), saved partial CSV results before raising, and added a **"Cases to skip"** box in Tab 5 so remaining stress tests can continue after restarting.

---

## 3. What I Learned

- **DSP shows what the ear hears:** Comparing waveforms, averaged FFT spectra, mel spectrograms, and F0 pitch contours side by side makes pitch shifts and tonal differences immediately visible.
- **Fair evaluation matters:** Never evaluate a preprocessing step against its own preprocessed output—using untouched ground-truth audio and held-out sentences completely reversed my initial assumption about noise cleaning.
- **Cleaner isn't always better:** On an already clean recording (`slt_sample.wav`), `noisereduce` strips subtle voice characteristics and hurts similarity (`0.435` vs `0.66`).
- **Prompt phrasing and temperature control stability:** Lowering temperature (`0.3`) and using plain 10–15 word statements keeps pitch steady, while very short texts, repeated words, and acronyms remain failure modes for zero-shot TTS.
- **Responsible AI by design:** Adding a consent gate and writing `"AI-generated speech"` into output WAV metadata are simple, practical safeguards for voice-cloning projects.
