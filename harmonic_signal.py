
import numpy as np
import matplotlib.pyplot as plt

sampling_rate = 16000
duration = 0.05

t = np.arange(
    0,
    duration,
    1 / sampling_rate
)

f0 = 100

# Fundamental + harmonics
signal = (
    10.0 * np.sin(2 * np.pi * f0 * t)
    + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
    + 0.25 * np.sin(2 * np.pi * 3 * f0 * t)
    + 0.125 * np.sin(2 * np.pi * 4 * f0 * t)
)

plt.figure(figsize=(10, 5))

plt.plot(t, signal)

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Complex Signal Containing Harmonics")

plt.grid()
plt.show()
