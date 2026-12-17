"""Voice Cloning Studio (Week 3): upload or record a voice, type text, hear it in that voice.

Run:
    python week3/studio.py
then open the address it prints (http://127.0.0.1:7860).

Pipeline:
  1. Reference audio: resampled to 16 kHz mono, optional noise reduction, edges trimmed,
     loudness set to -20 dBFS, cut to 15 s.
  2. XTTS-v2 clones the voice and speaks the text (Coqui, CPML licence: non-commercial).
  3. The result is compared with the reference: Mel-spectrograms with pitch, a pitch
     histogram, and ECAPA speaker similarity on the scale measured in Week 2.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from TTS.api import TTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "week1"))
from analyze import FMAX, FMIN, HOP, SR, mel_db, pitch  # noqa: E402  (Week 1 code)

MIN_REF_S, MAX_REF_S = 3.0, 15.0
TARGET_RMS_DB = -20.0
# Week 2 scale (CMU ARCTIC, ECAPA cosine): different speakers 0.09, same speaker 0.68
DIFFERENT_VOICE, SAME_VOICE = 0.092, 0.679
EXAMPLES_DIR = Path(os.environ.get("EXAMPLES_DIR", Path(__file__).resolve().parents[2] / "data" / "eval_set" / "refs"))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Loading XTTS-v2 and ECAPA on", device)
xtts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir="pretrained_models/spkrec-ecapa-voxceleb",
                                       run_opts={"device": device})


def prepare_reference(path, denoise):
    """Load the reference, clean it up, and save it as a 16 kHz wav for the model."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    if denoise:
        y = nr.reduce_noise(y=y, sr=SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    if len(y) / SR < MIN_REF_S:
        raise gr.Error(f"The voice sample is {len(y) / SR:.1f} s after trimming silence; it needs at least {MIN_REF_S:.0f} s of speech.")
    y = y[: int(MAX_REF_S * SR)]
    y = y * (10 ** (TARGET_RMS_DB / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    y = np.clip(y, -1, 1).astype(np.float32)
    out = Path(tempfile.mkdtemp()) / "reference.wav"
    sf.write(out, y, SR)
    return str(out), y


def similarity(a, b):
    """Cosine similarity of ECAPA speaker embeddings (both signals at 16 kHz)."""
    with torch.no_grad():
        ea = ecapa.encode_batch(torch.from_numpy(a).unsqueeze(0)).squeeze()
        eb = ecapa.encode_batch(torch.from_numpy(b).unsqueeze(0)).squeeze()
    return float(torch.nn.functional.cosine_similarity(ea, eb, dim=0))


def comparison_figure(ref, out):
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


def clone(ref_path, text, denoise, consent):
    if not consent:
        raise gr.Error("Please confirm you have the speaker's permission to clone this voice.")
    if not ref_path:
        raise gr.Error("Upload or record a voice sample first.")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type the text you want spoken.")

    clean_path, ref = prepare_reference(ref_path, denoise)
    out_path = str(Path(tempfile.mkdtemp()) / "cloned.wav")
    start = time.time()
    xtts.tts_to_file(text=text, speaker_wav=[clean_path], language="en", file_path=out_path)
    gen_s = time.time() - start

    out, _ = librosa.load(out_path, sr=SR, mono=True)
    sim = similarity(ref, out)
    closeness = (sim - DIFFERENT_VOICE) / (SAME_VOICE - DIFFERENT_VOICE) * 100
    if closeness >= 100:
        verdict = "at or above the level of two real recordings of the same person"
    elif closeness <= 0:
        verdict = "no closer than a different person"
    else:
        verdict = f"about **{closeness:.0f}%** of the way from 'different person' to 'same person'"
    report = (
        f"**Speaker similarity: {sim:.3f}** (ECAPA cosine)\n\n"
        f"On the Week 2 scale, a different person scores about {DIFFERENT_VOICE:.2f} and the same person about {SAME_VOICE:.2f}. "
        f"This clone is {verdict}.\n\n"
        f"Reference used: {len(ref) / SR:.1f} s · generated {len(out) / SR:.1f} s of speech in {gen_s:.1f} s on {device}."
    )
    return out_path, report, comparison_figure(ref, out)


examples = []
for spk in ["clb", "rms"]:
    p = EXAMPLES_DIR / f"{spk}_ref6s.wav"
    if p.exists():
        examples.append([str(p), "The quick brown fox jumps over the lazy dog, and the studio hears every word.", False, True])

with gr.Blocks(title="Voice Cloning Studio") as demo:
    gr.Markdown(
        "# Voice Cloning Studio\n"
        "Give a 3–15 second voice sample and some text. The studio speaks the text in that voice "
        "using XTTS-v2, then shows how close the clone is to the original."
    )
    with gr.Row():
        with gr.Column():
            ref_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Voice sample (3–15 s)")
            text_in = gr.Textbox(label="Text to speak", lines=3, max_length=400)
            denoise_in = gr.Checkbox(label="Reduce background noise (only for noisy recordings: it can remove parts of clean speech)", value=False)
            consent_in = gr.Checkbox(label="I have the speaker's permission to clone this voice", value=False)
            go = gr.Button("Clone voice", variant="primary")
        with gr.Column():
            audio_out = gr.Audio(label="Cloned speech", type="filepath")
            report_out = gr.Markdown()
    plot_out = gr.Plot(label="Reference vs clone")
    if examples:
        gr.Examples(examples, inputs=[ref_in, text_in, denoise_in, consent_in], label="CMU ARCTIC examples")
    gr.Markdown(
        "Model: XTTS-v2 (Coqui Public Model Licence, non-commercial use only). "
        "Example voices: CMU ARCTIC, Carnegie Mellon University. Clone only voices you have permission to use."
    )
    go.click(clone, inputs=[ref_in, text_in, denoise_in, consent_in], outputs=[audio_out, report_out, plot_out])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
