"""Generate a sine wave and plot its waveform and FFT spectrum."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save PNGs without needing a display window
import matplotlib.pyplot as plt
import numpy as np


def create_sine_wave(freq, sample_rate=22050, duration=1.0):
    """Build time values and sine wave samples for a single frequency."""
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    signal = 0.8 * np.sin(2.0 * np.pi * freq * t)
    return t, signal


def get_fft(signal, sample_rate):
    """Run an FFT on the signal and return frequencies, magnitudes, and peak Hz."""
    window = np.hanning(len(signal))
    magnitudes = np.abs(np.fft.rfft(signal * window))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)

    peak_index = int(np.argmax(magnitudes))
    peak_hz = float(freqs[peak_index])

    max_mag = float(np.max(magnitudes))
    if max_mag > 0:
        magnitudes = magnitudes / max_mag

    return freqs, magnitudes, peak_hz


def save_plot(
    freq=440.0,
    out_path="outputs/sine_fft_440.png",
    sample_rate=22050,
    duration=1.0,
):
    """Plot the first 20 ms of the sine wave along with its FFT spectrum."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    if freq <= 0 or freq >= sample_rate / 2.0:
        raise ValueError(f"Frequency must be between 0 and {sample_rate / 2.0:.1f} Hz.")

    t, signal = create_sine_wave(freq, sample_rate=sample_rate, duration=duration)
    freqs, magnitudes, peak_hz = get_fft(signal, sample_rate)

    fig, (ax_wave, ax_fft) = plt.subplots(2, 1, figsize=(9.5, 6))

    # Show only the first 20 ms so individual wave cycles are easy to see
    zoom_samples = min(len(t), int(0.020 * sample_rate))
    ax_wave.plot(t[:zoom_samples] * 1000.0, signal[:zoom_samples], color="#1f77b4", lw=1.6)
    ax_wave.set_title(f"Sine Wave (First 20 ms, {freq:.1f} Hz, sr={sample_rate} Hz)")
    ax_wave.set_xlabel("Time (ms)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.05, 1.05)
    ax_wave.grid(True, alpha=0.3)

    max_plot_hz = min(float(freqs[-1]), max(2000.0, freq * 2.5))
    visible = freqs <= max_plot_hz
    ax_fft.plot(freqs[visible], magnitudes[visible], color="#d62728", lw=1.5)
    ax_fft.axvline(peak_hz, color="#2ca02c", ls="--", lw=1.2)
    ax_fft.annotate(
        f"Peak: {peak_hz:.1f} Hz",
        xy=(peak_hz, 1.0),
        xytext=(peak_hz + max_plot_hz * 0.04, 0.85),
        arrowprops={"arrowstyle": "->", "color": "#2ca02c"},
        fontweight="bold",
        color="#2ca02c",
    )
    ax_fft.set_title("FFT Magnitude Spectrum")
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Normalized Magnitude")
    ax_fft.set_ylim(0.0, 1.12)
    ax_fft.grid(True, alpha=0.3)

    plt.tight_layout()

    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved plot to {output} (input: {freq:.1f} Hz, FFT peak: {peak_hz:.1f} Hz)")
    return peak_hz


def main():
    parser = argparse.ArgumentParser(description="Generate a sine wave and plot its FFT.")
    parser.add_argument("--freq", type=float, default=440.0, help="Frequency in Hz (default: 440.0)")
    parser.add_argument("--out", default="outputs/sine_fft_440.png", help="Output PNG path")
    parser.add_argument("--sr", type=int, default=22050, help="Sample rate in Hz (default: 22050)")
    args = parser.parse_args()

    save_plot(freq=args.freq, out_path=args.out, sample_rate=args.sr)


if __name__ == "__main__":
    main()
