
import numpy as np
import matplotlib.pyplot as plt

sampling_rate = 16000
duration = 0.05

t = np.arange(
    0,
    duration,
    1 / sampling_rate
)

# Signal 1: 100 Hz, amplitude 1
signal1 = 1.0 * np.sin(2 * np.pi * 100 * t)

# Signal 2: 300 Hz, amplitude 1
signal2 = 1.0 * np.sin(2 * np.pi * 300 * t)

# Signal 3: 100 Hz, amplitude 0.3
signal3 = 0.3 * np.sin(2 * np.pi * 100 * t)

plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(t, signal1)
plt.title("100 Hz, Amplitude 1")
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(t, signal2)
plt.title("300 Hz, Amplitude 1")
plt.grid()

plt.subplot(3, 1, 3)
plt.plot(t, signal3)
plt.title("100 Hz, Amplitude 0.3")
plt.grid()

plt.tight_layout()
plt.show()
