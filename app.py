"""Voice Cloning Studio: record or upload a voice, type text, hear it spoken.

Uses Coqui XTTS-v2 (via the coqui-tts package) for zero-shot voice cloning,
noisereduce for optional input cleaning, and Gradio for the web interface.
Shows the reference and generated Mel-spectrograms side by side.

Run:
    python app.py

Only clone your own voice or a voice you have permission to use.
"""

import os

os.environ["COQUI_TOS_AGREED"] = "1"  # accepts XTTS's non-commercial licence

import gradio as gr
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # draw to a file, works without a screen
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)

# Load the model once at start-up (downloads about 2 GB the first time)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)


def spectrogram_png(ref_path, gen_path, out_path="compare.png"):
    """Save the reference and generated Mel-spectrograms side by side as a PNG."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True, layout="constrained")
    for axis, path, name in zip(
        ax, [ref_path, gen_path], ["Reference (as used)", "Generated"]
    ):
        y, sr = librosa.load(path, sr=22050)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(
            mel_db, sr=sr, x_axis="time", y_axis="mel", ax=axis
        )
        axis.set_title(name)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.savefig(out_path, dpi=100, format="png")
    plt.close(fig)
    return out_path


def clone(ref_path, text, language, clean):
    """Clone the voice in ref_path saying text. Returns (audio path, plot path)."""
    if ref_path is None:
        raise gr.Error("Please record or upload a voice clip first.")
    if not text or not text.strip():
        raise gr.Error("Please type some text.")

    # Load the reference clip, optionally remove background noise
    y, sr = librosa.load(ref_path, sr=22050)
    if clean:
        y = nr.reduce_noise(y=y, sr=sr)
    sf.write("ref_used.wav", y, sr)

    # Generate speech in that voice
    tts.tts_to_file(
        text=text,
        speaker_wav="ref_used.wav",
        language=language,
        file_path="generated.wav",
    )

    png = spectrogram_png("ref_used.wav", "generated.wav")
    return "generated.wav", png


demo = gr.Interface(
    fn=clone,
    inputs=[
        gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Reference voice (5-10 seconds, your own voice)",
        ),
        gr.Textbox(
            label="Text to speak",
            lines=3,
            value="Hello, this is an AI generated voice for my college project.",
        ),
        gr.Dropdown(["en", "hi"], value="en", label="Language"),
        gr.Checkbox(value=True, label="Clean background noise first"),
    ],
    outputs=[
        gr.Audio(label="Generated voice (AI generated)"),
        gr.Image(label="Reference vs generated spectrogram", type="filepath"),
    ],
    title="Voice Cloning Studio",
    description="Only use your own voice or a voice you have permission to clone.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
