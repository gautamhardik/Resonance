import sys
import torch
from TTS.api import TTS

# Usage: python scripts/02_first_tts.py samples/my_voice.wav "Hello, this is my cloned voice."
speaker_wav = sys.argv[1] if len(sys.argv) > 1 else "samples/my_voice.wav"
text = sys.argv[2] if len(sys.argv) > 2 else "Hello, this is my first voice cloning test."

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# First run downloads the model (about 2 GB)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

tts.tts_to_file(
    text=text,
    speaker_wav=speaker_wav,
    language="en",
    file_path="outputs/first_clone.wav",
)
print("Saved outputs/first_clone.wav")
