"""Week 1: waveform, FFT and Mel-spectrogram analysis of a voice recording.

Run:  python audio_analysis/analyze.py --audio samples/my_voice.wav
      python audio_analysis/analyze.py --compare samples/me.wav samples/friend.wav
      python audio_analysis/analyze.py --demo          (uses librosa's example speech)
"""
import argparse
import os

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # draw to files; also safe inside a web server
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_audio(path, sr=22050, duration=None):
    """Load an audio file as mono at a fixed sample rate."""
    y, sr = librosa.load(path, sr=sr, mono=True, duration=duration)
    return y, sr


def plot_waveform(y, sr, ax, title="Waveform"):
    """Amplitude over time."""
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")


def compute_fft(y, sr):
    """FFT turns the signal from 'amplitude vs time' into 'strength vs frequency'."""
    spectrum = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    return freqs, spectrum


def plot_fft(y, sr, ax, title="FFT (frequency content)", max_hz=4000):
    freqs, spectrum = compute_fft(y, sr)
    ax.plot(freqs, spectrum)
    ax.set_xlim(0, max_hz)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")


def compute_mel(y, sr, n_mels=128):
    """Mel-spectrogram in decibels: frequency (mel scale) vs time, coloured by loudness."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max)


def plot_mel(mel_db, sr, ax, title="Mel-spectrogram"):
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title(title)
    return img


def voice_stats(y, sr):
    """Median pitch (Hz) and average spectral centroid (a rough 'brightness' of timbre)."""
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    return {"median_pitch_hz": round(float(np.median(f0)), 1),
            "mean_centroid_hz": round(float(centroid.mean()), 1)}


def analyze(path, out_dir):
    """Save a 3-panel figure (waveform, FFT, Mel) for one file."""
    y, sr = load_audio(path)
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    plot_waveform(y, sr, axes[0])
    plot_fft(y, sr, axes[1])
    img = plot_mel(compute_mel(y, sr), sr, axes[2])
    fig.colorbar(img, ax=axes[2], format="%+2.0f dB")
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(out_dir, f"{name}_analysis.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"{name}: {voice_stats(y, sr)} -> saved {out_path}")
    return out_path


def compare(path_a, path_b, out_dir):
    """Side-by-side Mel-spectrograms of two voices, plus pitch and timbre numbers."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, path in zip(axes, (path_a, path_b)):
        y, sr = load_audio(path)
        name = os.path.splitext(os.path.basename(path))[0]
        plot_mel(compute_mel(y, sr), sr, ax, title=name)
        print(f"{name}: {voice_stats(y, sr)}")
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "voice_comparison.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print("Saved", out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", help="path to a .wav file")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two .wav files")
    parser.add_argument("--demo", action="store_true", help="use librosa's example speech")
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()

    if args.demo:
        analyze(librosa.example("libri1"), args.out)
        compare(librosa.example("libri1"), librosa.example("libri2"), args.out)
    elif args.compare:
        compare(args.compare[0], args.compare[1], args.out)
    elif args.audio:
        analyze(args.audio, args.out)
    else:
        parser.error("give --audio, --compare or --demo")


if __name__ == "__main__":
    main()
