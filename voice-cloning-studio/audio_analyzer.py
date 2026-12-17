"""Audio analyzer: waveform, frequency spectrum (FFT) and mel spectrogram of one or more WAV files.

Usage:
    python audio_analyzer.py my_voice.wav
    python audio_analyzer.py my_voice.wav friend_voice.wav        # compare voices side by side
    python audio_analyzer.py my_voice.wav -o result.png

Each file becomes one column. Rows: waveform, averaged FFT spectrum, mel spectrogram.
The median pitch (fundamental frequency, F0) of every file is printed in the terminal.
"""
import argparse
import os

import librosa
import librosa.display
import numpy as np
from matplotlib.figure import Figure
from scipy.signal import welch

SR = 22050  # all files are resampled to this rate so they can be compared fairly


def load_audio(path):
    """Load a WAV file as mono at SR, trim silence at both ends and normalise the volume."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    peak = np.max(np.abs(y)) if len(y) else 0
    return y / peak * 0.95 if peak > 0 else y


def median_pitch(y):
    """Median fundamental frequency (Hz) of the voiced parts, or None when no voice is found."""
    f0, _, _ = librosa.pyin(y, fmin=65, fmax=500, sr=SR)
    f0 = f0[~np.isnan(f0)]
    return float(np.median(f0)) if len(f0) else None


def analyze(paths, out_png):
    n = len(paths)
    fig = Figure(figsize=(6.5 * n, 10), layout="constrained")
    axes = fig.subplots(3, n, squeeze=False)

    for col, path in enumerate(paths):
        name = os.path.basename(path)
        y = load_audio(path)

        # 1) Waveform: air pressure over time
        t = np.arange(len(y)) / SR
        ax = axes[0, col]
        ax.plot(t, y, linewidth=0.5)
        ax.set_title(f"{name} - waveform")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_ylim(-1, 1)

        # 2) Frequency spectrum: averaged FFT (Welch method) shows which frequencies are present
        f, p = welch(y, fs=SR, nperseg=2048)
        p_db = 10 * np.log10(p + 1e-12)
        ax = axes[1, col]
        ax.plot(f, p_db, linewidth=0.8)
        ax.set_xlim(0, 5000)
        ax.set_ylim(p_db.max() - 80, p_db.max() + 5)
        ax.set_title(f"{name} - frequency spectrum (averaged FFT)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power (dB)")

        # 3) Mel spectrogram: FFT over short windows, on the mel scale (how human hearing spaces pitch)
        S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=80, fmax=8000)
        S_db = librosa.power_to_db(S, ref=np.max)
        ax = axes[2, col]
        img = librosa.display.specshow(S_db, sr=SR, hop_length=256, x_axis="time", y_axis="mel", fmax=8000, ax=ax)
        ax.set_title(f"{name} - mel spectrogram")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")

        pitch = median_pitch(y)
        print(f"{name}: {len(y) / SR:.1f} s, median pitch {pitch:.0f} Hz" if pitch else f"{name}: {len(y) / SR:.1f} s, pitch not detected")

    fig.savefig(out_png, dpi=150)
    print(f"Saved plots to {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot waveform, FFT spectrum and mel spectrogram of WAV files.")
    parser.add_argument("files", nargs="+", help="one or more audio files (WAV)")
    parser.add_argument("-o", "--output", default="analysis.png", help="output image name (default: analysis.png)")
    args = parser.parse_args()
    analyze(args.files, args.output)
