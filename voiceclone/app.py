"""Voice Cloning Studio: upload or record a voice, type text, hear it in that voice.

Run (after `pip install -e .`):
    python week3/studio.py
then open http://127.0.0.1:7860.

Pipeline:
  1. Reference audio: at most 60 s is decoded; it must contain at least 3 s of speech; it is
     resampled to 16 kHz mono, optionally denoised, trimmed, cut to 15 s and set to -20 dBFS
     (week3/audio_checks.py).
  2. XTTS-v2 speaks the text in that voice (Coqui, CPML licence: non-commercial only).
  3. The clone gets an inaudible AudioSeal watermark and WAV metadata saying it is
     AI-generated (week4/watermark.py).
  4. The clone is compared with the reference: Mel-spectrograms with pitch, a pitch
     histogram, and ECAPA speaker similarity shown as a low / medium / high match.
A second tab checks any audio file for the watermark.
Models load on first use, so importing this file is cheap (and testable).
"""
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np

from voiceclone import audio_checks as ac
from voiceclone import metrics
from voiceclone.config import REF_SCALE_DIFFERENT, REF_SCALE_SAME, XTTS_LANGUAGES

ROOT = Path(__file__).resolve().parents[1]

CPML_URL = "https://coqui.ai/cpml"
MAX_TEXT_CHARS = 400
MAX_UPLOAD = "20mb"
OUTPUT_TTL_S = 3600                      # clones are deleted after an hour
WORK_DIR = Path(os.environ.get("STUDIO_WORK_DIR", ROOT / ".studio_outputs"))
EXAMPLE_TEXT = "The quick brown fox jumps over the lazy dog, and the studio hears every word."
EXAMPLES = [ROOT / "site" / "assets" / "audio" / f"{s}_reference.wav" for s in ("clb", "rms")]


@lru_cache(maxsize=1)
def models():
    """Load XTTS-v2 (and warm up the ECAPA speaker encoder) once, on first use."""
    from TTS.api import TTS
    device = metrics.device()
    print("Loading XTTS-v2 and ECAPA on", device, flush=True)
    xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    metrics.ecapa()
    return xtts, device


def clean_old_outputs(now=None):
    """Delete studio outputs older than OUTPUT_TTL_S, so disk use stays bounded."""
    now = now or time.time()
    if not WORK_DIR.exists():
        return 0
    removed = 0
    for f in WORK_DIR.glob("*.wav"):
        if now - f.stat().st_mtime > OUTPUT_TTL_S:
            f.unlink(missing_ok=True)
            removed += 1
    return removed


def similarity(a, b):
    """Cosine similarity of ECAPA speaker embeddings (both signals at 16 kHz)."""
    return metrics.similarity(metrics.embed_audio(a), metrics.embed_audio(b))


def comparison_figure(ref, out):
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from voiceclone.analysis import FMAX, FMIN, HOP, SR, mel_db, pitch
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    for i, (y, name) in enumerate([(ref, "Your reference"), (out, "Cloned speech")]):
        librosa.display.specshow(mel_db(y), sr=SR, hop_length=HOP, x_axis="time", y_axis="mel", ax=ax[i])
        t, f0 = pitch(y)
        ax[i].plot(t, f0, color="w", lw=1.2)
        ax[i].set(title=f"{name}: Mel-spectrogram, pitch in white")
        voiced = f0[~np.isnan(f0)]
        if voiced.size:
            ax[2].hist(voiced, bins=40, range=(FMIN, FMAX), alpha=0.55, label=f"{name} (median {np.median(voiced):.0f} Hz)")
    ax[2].set(title="Pitch distribution", xlabel="F0 (Hz)", ylabel="Frames")
    ax[2].legend()
    return fig


def check_file(path):
    """Tell whether an audio file carries this studio's watermark (first 60 s are checked)."""
    from voiceclone import watermark
    if not path:
        raise gr.Error("Upload an audio file to check.")
    try:
        y = ac.load_audio(path, max_seconds=ac.MAX_LOAD_S, sr=watermark.MODEL_SR)
    except ac.AudioInputError as e:
        raise gr.Error(str(e)) from e
    prob, id_ok = watermark.detect(y, watermark.MODEL_SR)
    try:
        comment = watermark.read_tags(path).get("comment")
    except Exception:
        comment = None
    if prob > 0.5:
        verdict = f"**Watermark found** (confidence {prob:.2f}). " + ("The ID matches this studio." if id_ok else "The ID does not match this studio.")
    else:
        verdict = f"**No watermark found** (confidence {prob:.2f})."
    return f"{verdict}\n\nMetadata comment: {comment or 'none'}"


def clone(ref_path, text, denoise, consent, language="English", progress=gr.Progress()):  # noqa: B008  (Gradio injects progress this way)
    if not consent:
        raise gr.Error("Please confirm you have the speaker's permission to clone this voice.")
    if not ref_path:
        raise gr.Error("Upload or record a voice sample first.")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type the text you want spoken.")
    if len(text) > MAX_TEXT_CHARS:
        raise gr.Error(f"Please keep the text under {MAX_TEXT_CHARS} characters.")
    if language not in XTTS_LANGUAGES:
        raise gr.Error("Choose one of the listed languages.")

    progress(0.05, desc="Checking the voice sample")
    try:
        ref = ac.prepare_reference(ac.load_audio(ref_path), denoise=denoise)
    except ac.AudioInputError as e:
        raise gr.Error(str(e)) from e

    # Heavy imports only after the request has passed every check.
    import librosa
    import soundfile as sf
    from voiceclone import watermark

    clean_old_outputs()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    job = uuid.uuid4().hex[:12]
    ref_file, raw_file = WORK_DIR / f"{job}_ref.wav", WORK_DIR / f"{job}_raw.wav"
    out_file = WORK_DIR / f"{job}_clone.wav"
    xtts, device = models()
    try:
        sf.write(ref_file, ref, ac.SR)
        progress(0.15, desc=f"Cloning the voice on {device} (about 2 s per second of speech on CPU)")
        start = time.time()
        xtts.tts_to_file(text=text, speaker_wav=[str(ref_file)], language=XTTS_LANGUAGES[language], file_path=str(raw_file))
        gen_s = time.time() - start
        progress(0.8, desc="Adding the AI watermark")
        raw, out_sr = librosa.load(str(raw_file), sr=None, mono=True)
        watermark.save_tagged(out_file, watermark.embed(raw, out_sr), out_sr)
    finally:
        ref_file.unlink(missing_ok=True)       # intermediate files never outlive the request
        raw_file.unlink(missing_ok=True)

    progress(0.9, desc="Comparing voices")
    out = ac.load_audio(out_file)
    sim = similarity(ref, out)
    band = ac.match_band(sim)
    report = (
        f"**Voice match: {band}** (ECAPA similarity {sim:.2f})\n\n"
        f"For scale: a real recording scores about {REF_SCALE_SAME:.2f} against its own speaker's reference, "
        f"two different people about {REF_SCALE_DIFFERENT:.2f}. "
        "A single clip can vary a lot between runs, so treat this as a rough guide.\n\n"
        f"Reference used: {len(ref) / ac.SR:.1f} s · generated {len(out) / ac.SR:.1f} s of speech in {gen_s:.1f} s on {device}.\n\n"
        "**AI watermark:** embedded (AudioSeal), and the file is tagged as AI-generated in its metadata. "
        f"This output is covered by the [Coqui Public Model License]({CPML_URL}): non-commercial use only."
    )
    return str(out_file), report, comparison_figure(ref, out)


def create_app():
    with gr.Blocks(title="Voice Cloning Studio", delete_cache=(OUTPUT_TTL_S, OUTPUT_TTL_S)) as demo:
        gr.Markdown(
            "# Voice Cloning Studio\n"
            "Give a 3–15 second voice sample and some text. The studio speaks the text in that voice "
            "using XTTS-v2, then shows how close the clone is to the original. Every clone carries an "
            "inaudible watermark and is tagged as AI-generated."
        )
        with gr.Tab("Clone a voice"):
            with gr.Row():
                with gr.Column():
                    ref_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Voice sample (3–15 s of speech)")
                    text_in = gr.Textbox(label=f"Text to speak (up to {MAX_TEXT_CHARS} characters)", lines=3, max_length=MAX_TEXT_CHARS)
                    denoise_in = gr.Checkbox(label="Reduce background noise (only for noisy recordings: it can remove parts of clean speech)", value=False)
                    lang_in = gr.Dropdown(list(XTTS_LANGUAGES), value="English", label="Language of the text (quality was measured for English only)")
                    consent_in = gr.Checkbox(label="I have the speaker's permission to clone this voice", value=False)
                    go = gr.Button("Clone voice", variant="primary")
                with gr.Column():
                    audio_out = gr.Audio(label="Cloned speech (watermarked)", type="filepath")
                    report_out = gr.Markdown()
            plot_out = gr.Plot(label="Reference vs clone")
            examples = [[str(p), EXAMPLE_TEXT, False, True, "English"] for p in EXAMPLES if p.exists()]
            if examples:
                gr.Examples(examples, inputs=[ref_in, text_in, denoise_in, consent_in, lang_in], label="CMU ARCTIC examples")
            go.click(clone, inputs=[ref_in, text_in, denoise_in, consent_in, lang_in], outputs=[audio_out, report_out, plot_out],
                     concurrency_limit=1)
        with gr.Tab("Check for watermark"):
            gr.Markdown("Upload any audio file to see whether it was made by this studio. The first 60 seconds are checked.")
            check_in = gr.Audio(sources=["upload"], type="filepath", label="Audio file")
            check_btn = gr.Button("Check")
            check_out = gr.Markdown()
            check_btn.click(check_file, inputs=check_in, outputs=check_out, concurrency_limit=2)
        gr.Markdown(
            f"Model: XTTS-v2 by Coqui, under the [Coqui Public Model License]({CPML_URL}) (non-commercial use only; "
            "this applies to the generated audio too). Watermark: AudioSeal (Meta, MIT). "
            "Example voices: CMU ARCTIC, Carnegie Mellon University. Clone only voices you have permission to use."
        )
    demo.queue(max_size=8)
    return demo


if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", server_port=7860, max_file_size=MAX_UPLOAD)
