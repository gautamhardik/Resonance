# Voice Cloning & Speech Synthesis Studio

Give it a few seconds of someone's voice and any text, and it speaks the text in that voice.
This project compares two open-source zero-shot voice-cloning models on four CMU ARCTIC speakers,
measures how close the clones get, wraps the better model in a web studio, and marks every clone
with an inaudible watermark.

Tinkering Lab Winter Projects 2026 · Hardik Gautam

## Results at a glance
| System (10 s reference) | Speaker similarity | Word error rate |
| :--- | ---: | ---: |
| Real recording, same speaker | 0.679 | 3.8% |
| **XTTS-v2** | **0.586** | 6.3% |
| OpenVoice V2 | 0.316 | 8.0% |
| Real recording, different speaker | 0.092 | — |

- **Similarity:** the cosine between ECAPA speaker embeddings, averaged over 4 speakers × 10 held-out sentences.
- **XTTS-v2** closes about 84% of the gap from "different person" to "same person". OpenVoice V2 closes about 38%.
- **The watermark** is detected on 100% of clones, with 0% false alarms, including after resampling and added noise. It leaves speaker similarity unchanged.

Details are in [week2/README.md](week2/README.md) (models and scores) and [week3/README.md](week3/README.md) (studio).

## Repository map
| Folder | Week | What it holds |
| :--- | :--- | :--- |
| `week1/` | 1 | `analyze.py`: waveform, FFT spectrum, Mel-spectrogram and pitch; multi-speaker comparison |
| `scripts/` | 1 | `dataset_quality.py`: per-clip quality report for the dataset |
| `week2/` | 2 | `build_eval_set.py` (references and held-out test sentences); Kaggle notebooks for XTTS-v2 and OpenVoice V2 |
| `week3/` | 3 | `score.py` (speaker similarity + word error rate), `compare.py` (table and chart), `studio.py` (Gradio app) |
| `week4/` | 4 | `watermark.py` (AudioSeal + metadata), `test_watermark.py`, `build_site_assets.py` |
| `site/` | 4 | Static showcase page with audio samples (deployable as-is, e.g. on Vercel) |
| `figures/` | — | Plots and result tables used in the READMEs |

## Run the studio
```bash
python -m venv .venv && .venv\Scripts\activate          # Python 3.11
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python week3/studio.py                                    # open http://127.0.0.1:7860
```
The first run downloads XTTS-v2 and asks you to accept its licence (CPML, non-commercial use only).

## Data
CMU ARCTIC (http://festvox.org/cmu_arctic/), speakers clb, slt, bdl and rms. The audio is not stored in this repo, apart from the few samples on the showcase page.

## Credits
Borrowed (not this project's own work):
- **Cloning models:** XTTS-v2 (Coqui, CPML), OpenVoice V2 and MeloTTS (MyShell, MIT).
- **Watermark:** AudioSeal (Meta, MIT).
- **Speaker similarity:** SpeechBrain ECAPA.
- **Transcription:** faster-whisper.
- **Audio, UI and data:** librosa, Gradio, and the CMU ARCTIC databases (Carnegie Mellon University).

This project's own work: the evaluation set and method, the analysis and scoring code, the Kaggle notebooks (including the fixes needed to run OpenVoice V2 today), the studio, the watermark integration and its tests, and the showcase page.

## Responsible use
The studio only clones after the user confirms they have the speaker's permission. Every output is watermarked and tagged as AI-generated, and the studio can check any file for the watermark.
