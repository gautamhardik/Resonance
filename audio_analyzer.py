"""Audio analyzer: waveform, Mel-spectrogram and pitch for a .wav file.

Usage:
    python audio_analyzer.py path/to/clip.wav
    python audio_analyzer.py clip.wav --out my_plot.png --n-mels 128
"""

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # draw to a file, works without a screen
import matplotlib.pyplot as plt
import numpy as np


def analyze(wav_path, out_path=None, n_mels=128, fmin=60, fmax=400):
    """Analyze one audio file, save a picture, and return the average pitch in Hz."""
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    # Load audio: y = list of samples, sr = samples per second
    y, sr = librosa.load(wav_path, sr=None)
    duration = len(y) / sr

    # Mel-spectrogram, converted to decibels so quiet sounds are visible
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pitch (fundamental frequency) for each time frame; NaN where unvoiced
    f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
    times = librosa.times_like(f0, sr=sr)
    mean_pitch = float(np.nanmean(f0)) if np.any(~np.isnan(f0)) else float("nan")

    # Three stacked plots
    fig, ax = plt.subplots(3, 1, figsize=(10, 10), layout="constrained")

    librosa.display.waveshow(y, sr=sr, ax=ax[0])
    ax[0].set_title(f"Waveform: loudness over time ({wav_path.name})")

    img = librosa.display.specshow(
        mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax[1]
    )
    ax[1].set_title("Mel-spectrogram: frequencies over time")
    fig.colorbar(img, ax=ax[1], format="%+2.0f dB")

    ax[2].plot(times, f0)
    ax[2].set_title(f"Pitch contour (average {mean_pitch:.1f} Hz)")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel("Pitch (Hz)")
    ax[2].set_xlim(0, duration)

    out_path = Path(out_path) if out_path else wav_path.with_suffix(".png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"File:           {wav_path}")
    print(f"Sampling rate:  {sr} Hz")
    print(f"Duration:       {duration:.2f} s")
    print(f"Average pitch:  {mean_pitch:.1f} Hz")
    print(f"Saved plot:     {out_path}")
    return mean_pitch


def main():
    parser = argparse.ArgumentParser(description="Plot waveform, Mel-spectrogram and pitch.")
    parser.add_argument("wav", help="path to a .wav file")
    parser.add_argument("--out", help="output image path (default: next to the audio file)")
    parser.add_argument("--n-mels", type=int, default=128, help="number of Mel bands")
    args = parser.parse_args()
    analyze(args.wav, args.out, args.n_mels)


if __name__ == "__main__":
    main()
