
import numpy as np
import matplotlib.pyplot as plt

# Original signal parameters
frequency = 5
duration = 1
sampling_rate = 200

# High-resolution reference signal
t = np.linspace(0, duration, 1000)
original_signal = np.sin(2 * np.pi * frequency * t)

# Sampled signal
sample_times = np.arange(0, duration, 1 / sampling_rate)
sampled_signal = np.sin(2 * np.pi * frequency * sample_times)

# Plot
plt.figure(figsize=(10, 5))

plt.plot(t, original_signal, label="Original signal")
plt.stem(sample_times, sampled_signal,
         linefmt="r-", markerfmt="ro",
         basefmt=" ", label="Sampled points")

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Sampling of a 5 Hz Sine Wave")
plt.legend()
plt.grid()
plt.show()
