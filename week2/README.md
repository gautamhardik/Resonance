# Week 2 — Zero-shot voice cloning: XTTS-v2 vs OpenVoice V2

## Setup
- **Speakers:** CMU ARCTIC clb, slt (female) and bdl, rms (male).
- **References:** for each speaker, consecutive `arctic_b` clips joined into roughly 3, 6 and 10 s of audio. Whole clips are joined, so the real lengths are 4.1–5.1 s, 6.2–8.4 s and 10.3–13.2 s. Edges are trimmed and loudness is set to −20 dBFS. Built by `build_eval_set.py`.
- **Test sentences:** `arctic_a0001`–`a0030`, which no reference contains. Each speaker's real recording of them is kept for scoring. (The first version used 10 sentences; widened to 30 after the audit.)
- **Models** (both run on a Kaggle T4 GPU, 4 speakers × 3 references × 30 sentences = 360 clips each; OpenVoice V2 also in 8 settings):

| Model | How it clones | Licence | Notebook |
| :--- | :--- | :--- | :--- |
| XTTS-v2 (Coqui, `coqui-tts`) | Generates speech directly from the text and the reference | CPML, non-commercial | `kaggle_xtts/` |
| OpenVoice V2 (MyShell) | MeloTTS speaks in its own base voice, then a tone colour converter changes the timbre to the reference speaker | MIT | `kaggle_openvoice/` |

## Results (scored by `week3/score.py`, tabulated by `week3/compare.py`)
![Model comparison](../figures/model_comparison.png)

| System | Reference | Held-out similarity (95% CI) | Gap closed | Word error rate |
| :--- | :--- | :--- | ---: | ---: |
| Real recording, same speaker | — | 0.684 | 100% | 1.3% |
| Real recording, different speaker | — | 0.089 | 0% | — |
| XTTS-v2 | 10 s | 0.443 (0.427–0.457) | 59% | 2.8% |
| XTTS-v2 | 6 s | 0.442 (0.429–0.455) | 59% | 2.3% |
| XTTS-v2 | 3 s | 0.408 (0.391–0.424) | 54% | 2.4% |
| OpenVoice V2 | 10 s | 0.225 (0.209–0.241) | 23% | 4.5% |
| OpenVoice V2 | 6 s | 0.220 (0.204–0.236) | 22% | 4.8% |
| OpenVoice V2 | 3 s | 0.221 (0.204–0.236) | 22% | 4.5% |
| MeloTTS base voice (no cloning) | — | 0.067 (0.056–0.077) | -4% | 3.2% |

**How to read it.**
- **Held-out similarity:** the cosine between ECAPA speaker embeddings of a clip and of the same speaker's real recordings of the *other* 29 test sentences. The model never heard these, so this measures the voice, not copying of the reference.
- **Baselines:** the speaker's own recordings score 0.684 against each other, and different speakers 0.089.
- **Gap closed:** the position between those two levels.
- **Confidence intervals:** 95% bootstrap over clips.
- **Word error rate:** a Whisper `small.en` transcript against the text, pooled over all words, with the same normalisation on both sides.

**What it shows.**
- **XTTS-v2 sounds much more like the target speaker:** 59% of the gap closed against 23% for OpenVoice V2, with non-overlapping confidence intervals.
- **OpenVoice settings don't matter.** Two ways of making the speaker embedding (whole reference, or split on silence) × four `tau` values all score 0.217–0.222 (`data/reports/scores_v3/ov_grid/`). The best one (split on silence, `tau` 0.3) is shown. Its converter changes timbre only: every clone of a sentence has the length and rhythm of the MeloTTS base voice, whatever the speaker.
- **OpenVoice does move the voice:** 0.22, against 0.067 for the unconverted MeloTTS voice.
- **Reference length (XTTS-v2, paired over the same sentences):**
  - 3 s → 6 s: +0.034 (95% CI +0.023 to +0.045), a measurable gain.
  - 6 s → 10 s: +0.000 (−0.009 to +0.010), no measurable difference.
- **Clarity:** all systems are close to real speech (1.3%): XTTS-v2 2.3–2.8%, OpenVoice V2 4.5–4.8%. Some errors are names such as "Whittemore", which the transcriber itself gets wrong.

**A correction.** The first version of this page reported "84% of the gap closed" for XTTS-v2. That number compared each clone with the very reference audio the model was given, which inflates it. The held-out metric above replaces it. Similarity to the reference is still in the score files (`sim_ref`) as a secondary measure.

**Limits.**
- **Data:** 4 speakers, all US English studio speech; one sampling seed per clip.
- **Similarity model:** ECAPA is itself a neural network trained on VoxCeleb, so it measures what that model treats as identity.
- **OpenVoice embedding:** its own `se_extractor` could not be installed here (it needs Whisper and `av`), so its splitting step was approximated with silence-based splitting.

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
