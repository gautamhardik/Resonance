# Week 3 — Voice Cloning Studio and scoring

## Studio (`studio.py`, code in `voiceclone/app.py`)
A Gradio web app: upload or record a voice sample, type English text, and hear the text in that voice (Chatterbox by Resemble AI, MIT licence).

```bash
pip install -r requirements-lock-windows-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
python week3/studio.py            # then open http://127.0.0.1:7860
```
The first run downloads Chatterbox (about 3 GB) from Hugging Face. If the download stalls, set `HF_HUB_DISABLE_XET=1` and try again.

What happens to a request:
1. **Checks before any model runs** (`voiceclone/audio_checks.py`):
   - The consent box must be ticked.
   - The text must be 1–400 characters, in English (the only language of this Chatterbox model).
   - Uploads are limited to 20 MB, and at most 60 s of audio is decoded.
   - Unreadable files are refused with a clear message.
   - Silent or near-silent samples are refused, and at least 3 s of speech is required.
2. **Reference clean-up:** 16 kHz mono, silence trimmed, cut to 15 s, loudness set to −20 dBFS. No noise reduction: it made Chatterbox clones worse for every noise type tested.
3. **Spoken consent (optional; required with `VOICECLONE_REQUIRE_SPOKEN_CONSENT=1`):** the speaker reads a random phrase with three code words. The recording passes only if all of the following hold:
   - it has speech;
   - it carries no studio watermark;
   - Whisper hears the phrase;
   - its voice matches the sample (ECAPA ≥ 0.43).

   The threshold sits between the lowest same-speaker score (0.470) and the highest different-speaker score (0.393) over 120 real CMU ARCTIC clips (`data/reports/scores_v3/consent_threshold.csv`).
4. **Cloning, within a time limit:** Chatterbox (default settings) speaks the text sentence by sentence. It adds its own Perth watermark.
   - Text that would clearly take longer than the limit (180 s on CPU, 60 s on GPU) is refused up front.
   - Generation stops between sentences once the limit is reached.
   - A progress bar shows each sentence.
5. **Watermark:** an inaudible AudioSeal watermark plus WAV metadata saying the file is AI-generated.
6. **Comparison:** Mel-spectrograms of reference and clone with pitch on top, a pitch histogram, and the ECAPA similarity shown as a **low / medium / high** match.
   - Single clips vary between runs (with XTTS-v2 the same input once scored 0.47 and once 0.71), so the studio shows a band, not a precise percentage.

**Housekeeping.**
- Intermediate files are deleted after each request.
- Clones and Gradio's cache are deleted after an hour.
- The queue holds at most 8 requests, and one clone runs at a time.

On a 16-thread CPU, Chatterbox took 21 s for a 77-character text (5 s of speech) and 50 s for 127 characters; a GPU is much faster.

The same pipeline is served as an HTTP API (`voiceclone/api.py`): see the main README.

## Scoring (`score.py`, `compare.py`)
- **`score.py`:** scores every clip on:
  - **held-out speaker similarity** (primary): against the speaker's real recordings of other sentences;
  - **similarity to the reference** (secondary, inflated);
  - **similarity to the real recording** of the same sentence;
  - **Whisper `small.en` word error rate.**

  `--no-wer` skips transcription.
- **`compare.py`:** builds the results table (`figures/results_table.md` and `.csv`) with 95% bootstrap CIs, gap closed and pooled WER, plus the chart in `week2/README.md`.

```bash
python week3/score.py <eval_set_dir> <outputs_dir> <model_name> <out_csv> [--no-wer]
python week3/compare.py <scores_dir> figures
```
