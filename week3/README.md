# Week 3 — Voice Cloning Studio and scoring

## Studio (`studio.py`)
A Gradio web app: upload or record a 3–15 s voice sample, type text, and hear it in that voice (XTTS-v2).

```bash
pip install -r requirements.txt   # CPU build of torch: add --index-url https://download.pytorch.org/whl/cpu
python week3/studio.py            # then open http://127.0.0.1:7860
```
The first run downloads XTTS-v2 and asks you to accept its licence (CPML, non-commercial use only).

What happens to a request:
1. **Reference clean-up:** 16 kHz mono, optional noise reduction, silence trimmed, loudness set to −20 dBFS, cut to 15 s. Samples under 3 s are refused.
2. **Consent check:** cloning only runs after you tick that you have the speaker's permission.
3. **Cloning:** XTTS-v2 speaks the text in the reference voice.
4. **Comparison:** Mel-spectrograms of reference and clone with pitch drawn on top (using the Week 1 code), a pitch histogram, and ECAPA speaker similarity on the Week 2 scale (different person ≈ 0.09, same person ≈ 0.68).

On a CPU, cloning a 5 s sentence takes about 10 s.

Things noticed while testing:
- **Scores vary between runs.** XTTS samples randomly. The same `rms` reference and text scored 0.473 in one run and 0.710 in another. Model comparisons therefore use averages over many sentences (`score.py`), not single clips.
- **Noise reduction (`noisereduce`) is off by default.** On clean recordings it visibly removes parts of the speech in the spectrogram.

## Scoring (`score.py`, `compare.py`)
- `score.py`: for every clip, ECAPA speaker similarity against the reference and the real recording, plus Whisper `small.en` word error rate.
- `compare.py`: turns the score files into the table and chart in `week2/README.md`.

```bash
python week3/score.py <eval_set_dir> <outputs_dir> <model_name> <out_csv>
python week3/compare.py <scores_dir> figures
```
