import librosa
import librosa.display
import IPython.display as ipd
import numpy as np
import matplotlib.pyplot as plt

sample = 'sample.wav'
ipd.Audio(sample)
sample, sr = librosa.load(sample)

frame_size=2048
hop_size=512

s_sample = librosa.stft(sample,n_fft=frame_size,hop_length=hop_size)
print(s_sample.shape)

y_sample = np.abs(s_sample)**2

plt.figure(figsize=(25,10))
librosa.display.specshow(y_sample,sr=sr,hop_length=hop_size,x_axis="time",y_axis="linear")
plt.colorbar()
plt.xlim(0,5)
plt.ylim(0,1000)
plt.show()