"""Week 2: Zero-shot voice cloning using SpeechT5, SpeechBrain x-vectors, and HiFi-GAN."""

import librosa
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

# 1. Load pretrained SpeechT5 TTS model and HiFi-GAN vocoder
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")

# 2. Tokenize target text
text = "Hey! How are you?"
inputs = processor(text=text, return_tensors="pt")

# 3. Extract normalized 512-dim speaker embedding from reference audio (16 kHz mono)
ref_audio_path = "data/male_voices/my_voice.wav"
signal, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-xvect-voxceleb")
speaker_embeddings = classifier.encode_batch(torch.tensor(signal).unsqueeze(0))
speaker_embeddings = torch.nn.functional.normalize(speaker_embeddings, dim=2).squeeze(1)

# 4. Generate speech conditioned on text + speaker embedding and save to outputs/
speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)
sf.write("outputs/speecht5_sample.wav", speech.numpy(), samplerate=16000)
