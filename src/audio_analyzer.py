import numpy as np
import librosa
import librosa.display
import scipy as sp
import IPython.display as ipd
import matplotlib.pyplot as plt

#load audio file  in the player
audio_path = "data/female_voices/arctic_a0001.wav"
ipd.Audio(audio_path)

#load audio file
signal, sr = librosa.load(audio_path, sr=None, mono=False)

# signal properties
print(f"Shape of Signal: {signal.shape}")
print(f"Sampling Rate: {sr}")
print(f"Sample Duration (in seconds): {1/sr}")

signal_duration = librosa.get_duration(y = signal, sr = sr)
print(f"Signal Duration (in seconds): {signal_duration}")

def rms_energy_calculation(signal, frame_size, hop_length):
    rms_energies = []
    signal_duration = len(signal)
    for frame_indx in range(0, signal_duration, hop_length):
        frame = signal[frame_indx : frame_indx + frame_size]
        cur_rms = np.sqrt(np.mean(frame ** 2))
        rms_energies.append(cur_rms)
    mean_rms_energy = np.sum(rms_energies) / len(rms_energies)
    return mean_rms_energy

mean_rms = rms_energy_calculation(signal, frame_size=1024, hop_length=512)

zcr = librosa.feature.zero_crossing_rate(y = signal, frame_length = 2048, hop_length = 512)
mean_zcr = np.mean(zcr)

print(f"mean rms energy of signal: {mean_rms:.2}")
print(f"mean zero crossing rate of signal: {mean_zcr:.2}")

fig, axes = plt.subplots(3, 1, figsize = (14,10))

#plot waveform
librosa.display.waveshow(signal, sr = sr, alpha = 0.5, ax = axes[0])
axes[0].set_title("Waveform")

#<========= MEL SPECTROGRAMS =========>

# 1.Mel filter banks
mel_fb = librosa.filters.mel(n_fft = 2048, sr = sr, n_mels = 40)
# shape of filter banks will be (n_mels, frame_size/2 + 1)

img1 = librosa.display.specshow(mel_fb,
                         sr = sr,
                         n_fft = 2048,
                         x_axis = "linear",
                         ax = axes[1])
fig.colorbar(img1, ax = axes[1], format = "%+2.f")

# 2. Mel Spectrogram
mel_spectrogram = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=2048, hop_length=512, n_mels=40)
# shape of spectrogram is (n_banks, n_frames)

# 3. Log Mel Spectrograms (Power to Decibels)
log_mel_spectrogram = librosa.power_to_db(mel_spectrogram)

img2 = librosa.display.specshow(log_mel_spectrogram,
                         x_axis = "time",
                         y_axis = "mel",
                         sr = sr,
                         ax = axes[2])
fig.colorbar(img2, ax = axes[2], format = "%+2.f")

plt.tight_layout()
plt.savefig("outputs/female_audio.png", dpi = 150)
plt.show()


# Generate or load a .wav file with librosa.load (preserving native sample rate & channels).
# Print its sample rate, channels/shape, duration, mean RMS energy, and mean Zero Crossing Rate.
# Plot its Waveform and Mel-Spectrogram (dB) stacked in matplotlib and save to outputs