# Zero-Shot Voice Cloning Using XTTS-v2

## 1. Objective

Implement and evaluate a preliminary zero-shot voice cloning pipeline using the pretrained XTTS-v2 model. The objective is to generate intelligible speech from arbitrary input text while preserving the vocal characteristics of a reference speaker, without training or fine-tuning the model.

## 2. Model Architecture

XTTS-v2 is a multilingual text-to-speech model that supports zero-shot voice cloning through reference audio conditioning.

The architecture consists of:

- **GPT Conditioning Encoder:** Extracts acoustic conditioning information from reference audio.
- **Speaker Encoder:** Extracts speaker-specific embeddings representing vocal characteristics.
- **Autoregressive GPT:** Generates acoustic representations conditioned on input text and reference audio.
- **HiFi-GAN Decoder:** Converts acoustic representations into a speech waveform conditioned on the speaker embedding.

The model contains approximately 466.87 million parameters.

## 3. Dataset

The preliminary experiment uses the LibriSpeech ASR Dummy dataset.

- Dataset: https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy
- Language: English
- Reference sampling rate: 16 kHz
- Reference audio duration: Approximately 9.9 seconds

The dataset was selected as a lightweight alternative after encountering accessibility issues with the CMU ARCTIC dataset.

Reference recording permissions for voice cloning and redistribution remain to be verified. Reference recordings, generated recordings and raw speaker embeddings are not distributed with this implementation. Use appropriately authorized reference audio when reproducing the pipeline.

## 4. Methodology

1. Load and preprocess reference audio.
2. Perform waveform, FFT, STFT and mel-spectrogram analysis.
3. Load the pretrained XTTS-v2 model.
4. Extract GPT conditioning latents and speaker embeddings.
5. Generate speech from input text using zero-shot inference.
6. Analyze the generated waveform and mel-spectrogram.
7. Evaluate computational efficiency using Real-Time Factor (RTF).
8. Evaluate speaker similarity using pretrained ECAPA-TDNN embeddings and cosine similarity.
9. Evaluate speech intelligibility using Whisper ASR, Word Error Rate (WER) and Character Error Rate (CER).

## 5. Experimental Setup

| Component | Configuration |
|---|---|
| Environment | Google Colab |
| Python | 3.13.18 |
| PyTorch 2.14.1+cpu |
| Coqui TTS | 0.28.0 |
| Transformers | 5.24.1 |
| Device | CPU |
| Speaker verification | ECAPA-TDNN |
| ASR model | Whisper Tiny English |
| Output sampling rate | 24 kHz |
| KV caching | Disabled |

## 6. Experimental Results

Input text:

> Artificial intelligence is transforming the world.

| Metric | Result |
|---|---:|
| Total model parameters | 466,874,863 |
| GPT parameters | 441,018,563 |
| HiFi-GAN decoder parameters | 25,856,300 |
| Model loading time | 108.18 s |
| Reduction in available system RAM | 3.82 GiB |
| Speech synthesis time | 143.66 s |
| Generated audio duration | Approximately 3 s |
| Synthesis RTF | Approximately 47.89 |
| Speaker cosine similarity | 0.5802 |
| Word Error Rate | 0.00% |
| Character Error Rate | 0.00% |

The generated speech achieved zero transcription errors for the selected test sentence. The speaker similarity score indicates positive alignment between the reference and generated speaker embeddings.

These results represent a preliminary single-speaker, single-sentence baseline and should not be generalized to other speakers or linguistic content without further experimentation.

## 7. Compatibility Issue and Resolution

During inference, a compatibility issue was encountered between Coqui TTS 0.28.0 and Transformers 5.24.1 involving the handling of the `past_key_values` cache.

The issue resulted in an `AttributeError` during autoregressive generation.

The following workaround enabled successful inference:

```python
with torch.inference_mode():
    result = model.inference(
        text=TEXT,
        language="en",
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        use_cache=False
    )
```

Disabling KV caching avoids the observed cache-related error but may increase autoregressive generation time.

## 8. Reproduction Instructions

1. Open `notebooks/xtts_zero_shot.ipynb` in Google Colab.
2. Install the required dependencies listed in `requirements.txt`.
3. Prepare an appropriately authorized reference audio recording.
4. Load the pretrained XTTS-v2 model after reviewing its license.
5. Execute the inference and evaluation cells sequentially.

A GPU runtime is recommended for faster inference.

The XTTS-v2 pretrained model is subject to the Coqui Public Model License (CPML): https://tts-hub.github.io/cpml

## 9. Limitations

- Evaluation is limited to a single speaker and a single input sentence.
- CPU inference with disabled KV caching results in high latency.
- Speaker similarity has not been calibrated against same-speaker and different-speaker baselines.
- ASR-based evaluation is dependent on the accuracy of Whisper Tiny.
- Subjective naturalness and Mean Opinion Score (MOS) have not been evaluated.
- The reported change in available system RAM is not an isolated measurement of model memory consumption.

## 10. Future Work

- Multi-speaker and multi-sentence evaluation.
- Reference audio duration ablation.
- Effect of noise and reference audio quality.
- Single-reference versus multiple-reference conditioning.
- CPU versus GPU inference benchmarking.
- KV caching performance analysis.
- Comparison with alternative zero-shot voice cloning architectures.
- Subjective naturalness and speaker similarity evaluation.

## 11. References

- XTTS-v2: https://huggingface.co/coqui/XTTS-v2
- Coqui TTS: https://github.com/idiap/coqui-ai-TTS
- ECAPA-TDNN: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
- Whisper: https://huggingface.co/openai/whisper-tiny.en
- LibriSpeech ASR Dummy: https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy