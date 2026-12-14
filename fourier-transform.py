
import numpy as np
import matplotlib.pyplot as plt


sampling_rate = 1000
duration = 1

t = np.arange(
    0,
    duration,
    1 / sampling_rate
)


signal1 = np.sin(2 * np.pi * 100 * t)
signal2 = 0.5 * np.sin(2 * np.pi * 300 * t)
signal3 = 0.3 * np.sin(2 * np.pi * 400 * t)

signal = signal1 + signal2 + signal3


fft_result = np.fft.rfft(signal)


magnitude = np.abs(fft_result) / len(signal)

#Frequency bins
frequencies = np.fft.rfftfreq(
    len(signal),
    d=1 / sampling_rate
)

#time-domain signal
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(t[:100], signal[:100])
plt.title("Time Domain Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

# frequency-domain signal
plt.subplot(2, 1, 2)
plt.plot(frequencies, magnitude)
plt.title("Frequency Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 500)
plt.grid()

plt.tight_layout()
plt.show()
