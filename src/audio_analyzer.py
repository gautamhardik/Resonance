"""Analyze WAV audio files by plotting waveforms and Mel-spectrograms."""

import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # save PNGs without needing a display window
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def make_sample_wav(out_path, sample_rate=22050, duration=3.0, base_freq=220.0):
    """Create a synthetic voice-like WAV clip so you can test without a mic."""
    if sample_rate <= 0 or duration <= 0 or base_freq <= 0:
        raise ValueError("sample_rate, duration, and base_freq must all be positive.")

    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)

    # Slight pitch rise and fall so the Mel-spectrogram shows motion over time
    pitch_curve = base_freq * (1.0 + 0.15 * np.sin(2.0 * np.pi * 0.5 * t))
    phase = 2.0 * np.pi * np.cumsum(pitch_curve) / sample_rate

    # Mix the base frequency with harmonics to mimic a richer vocal timbre
    harmonics = [(1, 1.0), (2, 0.55), (3, 0.30), (4, 0.18), (5, 0.10)]
    audio = sum(weight * np.sin(mult * phase) for mult, weight in harmonics)

    # Shape the loudness into two syllable-like swells
    envelope = (
        0.65 * np.exp(-0.5 * ((t - 0.85) / 0.35) ** 2)
        + 0.85 * np.exp(-0.5 * ((t - 2.05) / 0.40) ** 2)
    )
    audio = audio * envelope

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = 0.85 * (audio / peak)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, audio.astype(np.float32), sample_rate, subtype="PCM_16")
    return str(target)


def load_wav(wav_path, sample_rate=22050):
    """Load a mono WAV file and check that it actually has audio samples."""
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    audio, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {wav_path}")
    return audio, int(sr)


def get_mel_db(audio, sample_rate, n_fft=2048, hop_length=512, n_mels=128, fmax=8000.0):
    """Compute a log-power Mel-spectrogram in decibels."""
    top_freq = min(fmax, sample_rate / 2.0) if fmax is not None else sample_rate / 2.0
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmax=top_freq,
    )
    return librosa.power_to_db(mel_power, ref=np.max)


def analyze_wav(
    wav_path,
    out_path="outputs/analysis.png",
    sample_rate=22050,
    n_mels=128,
    fmax=8000.0,
):
    """Plot a WAV clip's waveform and Mel-spectrogram and save the figure."""
    audio, sr = load_wav(wav_path, sample_rate=sample_rate)
    hop_length = 512
    n_fft = 2048
    top_freq = min(fmax, sr / 2.0)
    mel_db = get_mel_db(audio, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=top_freq)

    duration = len(audio) / sr
    peak_amp = float(np.max(np.abs(audio)))

    fig, (ax_wave, ax_mel) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.8),
        gridspec_kw={"height_ratios": [1, 1.35]},
        layout="constrained",
    )

    librosa.display.waveshow(audio, sr=sr, ax=ax_wave, color="#1f77b4")
    ax_wave.set_title(
        f"Waveform: {Path(wav_path).name} ({duration:.2f}s, sr={sr} Hz, peak={peak_amp:.2f})"
    )
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.grid(True, alpha=0.25)

    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmax=top_freq,
        vmin=-80.0,
        vmax=0.0,
        cmap="magma",
        ax=ax_mel,
    )
    ax_mel.set_title(f"Mel-Spectrogram ({n_mels} Mel bands, up to {int(top_freq)} Hz)")
    ax_mel.set_xlabel("Time (s)")
    ax_mel.set_ylabel("Frequency (Mel scale, Hz)")
    fig.colorbar(img, ax=ax_mel, format="%+2.0f dB", label="Power (dB)")

    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(
        f"Saved analysis to {output} "
        f"(duration: {duration:.2f}s, sr: {sr} Hz, peak: {peak_amp:.3f})"
    )
    return {"duration_s": duration, "sr": sr, "peak_amp": peak_amp, "out_path": str(output)}


def compare_wavs(
    wav_a,
    wav_b,
    out_path="outputs/comparison.png",
    label_a="Clip A",
    label_b="Clip B",
    sample_rate=22050,
    n_mels=128,
    fmax=8000.0,
):
    """Plot two WAV clips side by side on the same scales to compare pitch and timbre."""
    audio_a, sr_a = load_wav(wav_a, sample_rate=sample_rate)
    audio_b, sr_b = load_wav(wav_b, sample_rate=sample_rate)
    hop_length = 512
    n_fft = 2048
    top_freq = min(fmax, sample_rate / 2.0)

    mel_a = get_mel_db(audio_a, sr_a, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=top_freq)
    mel_b = get_mel_db(audio_b, sr_b, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=top_freq)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.5, 7.2),
        gridspec_kw={"height_ratios": [1, 1.35]},
        layout="constrained",
    )

    clips = [
        (0, audio_a, sr_a, mel_a, label_a, "#1f77b4"),
        (1, audio_b, sr_b, mel_b, label_b, "#ff7f0e"),
    ]
    last_img = None
    for col, audio, sr, mel_db, label, color in clips:
        ax_wave = axes[0, col]
        ax_mel = axes[1, col]

        librosa.display.waveshow(audio, sr=sr, ax=ax_wave, color=color)
        ax_wave.set_title(f"{label} Waveform ({len(audio) / sr:.2f}s)")
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_ylim(-1.05, 1.05)
        ax_wave.grid(True, alpha=0.25)

        last_img = librosa.display.specshow(
            mel_db,
            sr=sr,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            fmax=top_freq,
            vmin=-80.0,
            vmax=0.0,
            cmap="magma",
            ax=ax_mel,
        )
        ax_mel.set_title(f"{label} Mel-Spectrogram")
        ax_mel.set_xlabel("Time (s)")
        ax_mel.set_ylabel("Frequency (Mel scale, Hz)")

    if last_img is not None:
        fig.colorbar(
            last_img,
            ax=axes[1, :].ravel().tolist(),
            format="%+2.0f dB",
            label="Power (dB)",
            shrink=0.9,
        )

    fig.suptitle(f"Audio Comparison: {label_a} vs {label_b}", fontsize=13, fontweight="bold")

    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(
        f"Saved comparison to {output} "
        f"({label_a}: {len(audio_a) / sr_a:.2f}s, {label_b}: {len(audio_b) / sr_b:.2f}s)"
    )
    return str(output)


def main():
    parser = argparse.ArgumentParser(description="Plot waveforms and Mel-spectrograms for WAV files.")
    parser.add_argument("wav_path", nargs="?", help="Path to a .wav file to analyze")
    parser.add_argument("--out", default="outputs/analysis.png", help="Output PNG path")
    parser.add_argument("--generate-sample", metavar="WAV_OUT", help="Create a synthetic sample WAV and analyze it")
    parser.add_argument("--base-freq", type=float, default=220.0, help="Base pitch in Hz for --generate-sample")
    parser.add_argument("--compare", nargs=2, metavar=("WAV_A", "WAV_B"), help="Compare two WAV clips side by side")
    parser.add_argument("--label-a", default="Clip A", help="Label for the first compared clip")
    parser.add_argument("--label-b", default="Clip B", help="Label for the second compared clip")
    parser.add_argument("--sr", type=int, default=22050, help="Sample rate in Hz (default: 22050)")
    parser.add_argument("--n-mels", type=int, default=128, help="Number of Mel bands (default: 128)")
    parser.add_argument("--fmax", type=float, default=8000.0, help="Max Mel frequency in Hz (default: 8000.0)")
    args = parser.parse_args()

    if args.compare:
        compare_wavs(
            args.compare[0],
            args.compare[1],
            out_path=args.out,
            label_a=args.label_a,
            label_b=args.label_b,
            sample_rate=args.sr,
            n_mels=args.n_mels,
            fmax=args.fmax,
        )
        return

    if args.generate_sample:
        wav_file = make_sample_wav(args.generate_sample, sample_rate=args.sr, base_freq=args.base_freq)
        print(f"Generated sample WAV at {wav_file} (base_freq={args.base_freq:.1f} Hz)")
        analyze_wav(wav_file, out_path=args.out, sample_rate=args.sr, n_mels=args.n_mels, fmax=args.fmax)
        return

    if args.wav_path:
        analyze_wav(args.wav_path, out_path=args.out, sample_rate=args.sr, n_mels=args.n_mels, fmax=args.fmax)
        return

    parser.print_help()


if __name__ == "__main__":
    main()

