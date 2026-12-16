import sys
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Usage: python scripts/01_plot_audio.py samples/my_voice.wav
path = sys.argv[1] if len(sys.argv) > 1 else "samples/my_voice.wav"

y, sr = librosa.load(path, sr=None)
print(f"Loaded {path}: {len(y)/sr:.1f} seconds at {sr} Hz")

mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
mel_db = librosa.power_to_db(mel, ref=np.max)

fig, axes = plt.subplots(2, 1, figsize=(10, 6))

librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("Waveform")

img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1])
axes[1].set_title("Mel-spectrogram")
fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

plt.tight_layout()
plt.savefig("outputs/audio_plot.png", dpi=150)
print("Saved outputs/audio_plot.png")
