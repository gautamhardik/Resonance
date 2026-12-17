# Week 2 — Zero-shot voice cloning: XTTS-v2 vs OpenVoice V2

## Setup
- **Speakers:** CMU ARCTIC clb, slt (female) and bdl, rms (male).
- **References:** for each speaker, consecutive `arctic_b` clips joined into roughly 3, 6 and 10 s of audio. Whole clips are joined, so the real lengths are 4.1–5.1 s, 6.2–8.4 s and 10.3–13.2 s. Edges are trimmed and loudness is set to −20 dBFS. Built by `build_eval_set.py`.
- **Test sentences:** `arctic_a0001`–`a0010`, which no reference contains. Each speaker's real recording of them is kept for scoring.
- **Models** (both run on a Kaggle T4 GPU, 4 speakers × 3 references × 10 sentences = 120 clips each):

| Model | How it clones | Licence | Notebook |
| :--- | :--- | :--- | :--- |
| XTTS-v2 (Coqui, `coqui-tts`) | Generates speech directly from the text and the reference | CPML, non-commercial | `kaggle_xtts/` |
| OpenVoice V2 (MyShell) | MeloTTS speaks in its own base voice, then a tone colour converter changes the timbre to the reference speaker | MIT | `kaggle_openvoice/` |

## Results (scored by `week3/score.py`)
![Model comparison](../figures/model_comparison.png)

| System | Reference | Similarity to reference | Similarity to real sentence | Word error rate |
| :--- | :--- | ---: | ---: | ---: |
| Real recording (same speaker) | 10 s | 0.679 | — | 0.038 |
| Real recording (different speaker) | — | 0.092 | — | — |
| MeloTTS base voice (no cloning) | — | 0.080 | 0.088 | 0.031 |
| OpenVoice V2 | 3 s | 0.295 | 0.251 | 0.076 |
| OpenVoice V2 | 6 s | 0.291 | 0.250 | 0.080 |
| OpenVoice V2 | 10 s | 0.316 | 0.253 | 0.080 |
| XTTS-v2 | 3 s | 0.562 | 0.444 | 0.079 |
| XTTS-v2 | 6 s | 0.583 | 0.474 | 0.062 |
| XTTS-v2 | 10 s | 0.586 | 0.479 | 0.063 |

**How to read it.** Similarity is the cosine between ECAPA speaker embeddings. Two real recordings of the same person score about 0.68, and two different people about 0.09. Word error rate compares a Whisper `small.en` transcript with the sentence text.

What it shows:
- **XTTS-v2 sounds much more like the target speaker.** It closes about 84% of the gap between "different person" and "same person": (0.586 − 0.092) / (0.679 − 0.092) with the 10 s reference. OpenVoice V2 closes about 38%.
- **OpenVoice does move the voice.** Its clones score 0.29–0.32, against 0.08 for the unconverted MeloTTS voice. The converter changes timbre only: every clone of a sentence has the same length and rhythm as the MeloTTS voice, whatever the speaker.
- **Reference length.** For XTTS-v2, going from 3 s to 6 s helps a little on both similarity and errors. Going from 6 s to 10 s changes almost nothing.
- **Clarity.** Both models make more word errors than real speech (6–8% against 3.8%). Many of these are names ("Whittemore", "Steels") and "etc.", so they are partly transcription problems, not only synthesis problems.

**Limits.** These are 10 sentences × 4 speakers, so small differences (for example XTTS 6 s against 10 s) are within noise. The OpenVoice speaker embedding was taken from the whole trimmed reference. OpenVoice's own `se_extractor` first splits the reference with VAD/Whisper, which might score differently. The similarity model (ECAPA) is itself a neural network trained on VoxCeleb, so it measures what that model treats as identity.

## Speed (Kaggle T4)
| Model | Model load | Mean time per clip | Real-time factor |
| :--- | ---: | ---: | ---: |
| XTTS-v2 | 43.0 s | 1.5 s | 0.45 |
| OpenVoice V2 (MeloTTS + converter) | 5.6 s | 0.9 s | 0.33 |

## Problems met and fixed (OpenVoice)
| Problem | Fix |
| :--- | :--- |
| OpenVoice pins numpy 1.22, librosa 0.9.1 and transformers 4.27.4; Kaggle runs Python 3.13 | Separate Python 3.10 environment built with `uv` |
| The S3 checkpoint link in the OpenVoice docs returns 404 | Same files from Hugging Face `myshell-ai/OpenVoiceV2` |
| Its dependency list pulls `faster-whisper` → `av==10`, which will not build | Install OpenVoice with `--no-deps` and add only the converter's imports |
| librosa 0.9.1 needs `pkg_resources` | Add `setuptools<70` and `numpy<2` |
| `ToneColorConverter(enable_watermark=False)` raises TypeError (the option is forwarded to the base class) | Build the converter through `OpenVoiceBaseClass.__init__` and set no watermark model |

## Dataset credit
CMU ARCTIC databases, Carnegie Mellon University (John Kominek and Alan W Black). Clips were trimmed, loudness-normalised and joined for the references.
