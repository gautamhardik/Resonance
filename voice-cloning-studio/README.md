# Voice Cloning & Speech Synthesis Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Digant08/voice-cloning-studio/blob/main/Voice_Cloning_Studio_v7.ipynb)

Zero-shot voice cloning with **XTTS-v2** (`coqui-tts`) on Google Colab (T4 GPU), paired with Digital Signal Processing (DSP) plots, objective voice-similarity checks, and a **5-tab Gradio web app**.

Built for **Tinkering Lab — Winter Projects 2026 (IIT Roorkee)**.

---

## Step-by-Step Run Instructions (Beginner Friendly)

1. **Open the notebook in Google Colab:** Click the **Open in Colab** badge at the top of this page.
2. **Turn on a GPU:** In Colab, click **Runtime > Change runtime type**, select **T4 GPU**, and click **Save**.
3. **Run all cells:** Click **Runtime > Run all**.
   - Cell 1 installs the packages (including `transformers==4.57.6`). If Colab shows a **"Restart session"** button after installing, click it and then click **Runtime > Run all** again.
   - Cell 2 downloads and loads **XTTS-v2** (~2 GB the first time).
   - Cell 3 sets up DSP plots/metrics and loads **Whisper-small** (~1 GB the first time) to check speech clarity.
   - Cells 4–6 build and launch the Gradio web app.
4. **Open the web app:** Scroll to the bottom of Cell 6 and click the printed **`gradio.live`** link.
5. **Test it with the included voice sample:**
   - Upload `slt_sample.wav` from this repository (a 12.9-second clean US female speech sample from the CMU ARCTIC `slt` dataset — ~13.5 s before silence trimming).
   - Tick the **consent checkbox**.
   - Try any of the 5 tabs.

---

## Folder Structure

```text
voice-cloning-studio/
├── Voice_Cloning_Studio_v7.ipynb   # Main Colab notebook (setup, DSP metrics, 5-tab Gradio studio)
├── audio_analyzer.py               # Standalone DSP CLI for waveform, FFT, mel spectrogram, and pitch
├── results/                        # Saved Colab evaluation plots/CSVs and slt_analysis.png (9 files)
├── slt_sample.wav                  # CMU ARCTIC "slt" reference voice sample
├── README.md                       # Project overview, setup steps, results, and ethics note
├── SHORT_NOTES.md                  # Tools used, bugs fixed, and key takeaways
├── requirements.txt                # Python dependencies (with transformers==4.57.6 pinned)
└── .gitignore                      # Ignores generated audio and Colab CSV/PNG outputs
```

---

## Audio Analyzer

Standalone script to plot the waveform, averaged FFT spectrum, and mel spectrogram of one or more WAV files and print their median pitch (F0):

```bash
python audio_analyzer.py a.wav [b.wav] -o out.png
```

---

## Inside the 5-Tab Gradio Studio

1. **Clone a voice:** Upload or record a 5–15 s voice sample, enter text, generate cloned speech, and view side-by-side **waveform**, **averaged FFT spectrum**, **mel spectrogram**, and **pitch (F0) contour** plots plus similarity, pitch, spectrum distance, and Word Error Rate (WER) metrics.
2. **Experiments:** Sweeps sample length, noise cleaning on/off, and sampling temperature against the untouched full sample.
3. **Held-out test:** Downloads real `slt` recordings of sentences *not* in `slt_sample.wav` and compares cloned vs. real speech saying the exact same words.
4. **Best-settings sweep:** Tests sample lengths and temperatures on held-out sentences to find the closest match.
5. **Worst-case stress test:** Runs 13 challenging inputs (questions, exclamations, long text, numbers/dates, tongue twisters, very short text, names/acronyms, repeated words, Hindi text, noisy samples, 3 s sample) and flags failures automatically.

---

## Key Results

### Recommended Final Settings
- **Noise cleaning:** Off (for clean recordings)
- **Temperature:** `0.3`
- **Reference sample length:** Up to `15 seconds`
- **Prompt style:** Plain statements of `10 to 15 words`

### Held-Out & Pitch Findings

| Test / Condition | Result | Notes |
|---|---|---|
| Real-voice reference similarity | `0.79` | Reference similarity baseline for real speech |
| Held-out similarity (noise cleaning **off**) | `0.66` | Best match on clean reference audio |
| Held-out similarity (noise cleaning **on**) | `0.435` | Spectral noise reduction degrades clean speech |
| Plain statements (10–15 words) | Pitch stays stable | Closest match to the speaker's natural pitch |
| Questions | Pitch rises by ~`17%` | Sounds less like the original speaker |

### Worst Cases Observed
- **Repeated words** (e.g., `"No, no, no, no, no, no, no."`)
- **Very short text** (e.g., `"Yes."`)
- **Names and acronyms** (e.g., `"Tinkering Lab"`, `"IIT Roorkee"`, `"XTTS"`)

---

## Known Limitations

- **Short, repetitive, or acronym-heavy prompts** can cause mispronunciation, unstable timing, or voice drift.
- **Questions and expressive punctuation** push pitch upward (~17% on questions), reducing speaker similarity.
- **Noise reduction (`noisereduce`) hurts clean audio** (dropping held-out similarity from `0.66` to `0.435`), so it should only be enabled for genuinely noisy recordings.
- **GPU requirement & CUDA edge cases:** XTTS-v2 needs a GPU (such as Colab's T4) to run quickly; very low temperatures (below `0.3`) or heavy stress inputs can crash the CUDA runtime, requiring **Runtime > Restart session**.
- **Temporary public URLs:** Colab's `gradio.live` share link expires after 72 hours, so anyone wanting to run the studio later should open the notebook in Colab.

---

## Ethics & Consent

- **Consent required:** Clone **only your own voice** or voices where you have explicit permission / consented open-research datasets (such as CMU ARCTIC speaker `slt`). The Gradio interface requires ticking a consent confirmation before generating audio.
- **AI-generated labelling:** Every generated `.wav` file is automatically tagged in its WAV metadata (`title = "AI-generated speech"`, plus an explanatory `comment`) so outputs remain identifiable as synthetic speech.
- **Model licence:** Coqui XTTS-v2 is released under a non-commercial licence (CPML), suitable for coursework and research demos only.

---

**Dataset credit:** voice samples are from the CMU ARCTIC corpus (http://festvox.org/cmu_arctic/), speaker slt.
