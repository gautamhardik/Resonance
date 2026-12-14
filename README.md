# Voice Cloning with Transfer Learning

## Proposed Method
Work in progress. This is an initial outline, not the final method.

### Goal
Clone a target speaker's voice from a small amount of audio, using a pretrained
text-to-speech model that is fine-tuned on the target speaker (transfer learning).

### Approach
1. **Base model:** start from a pretrained multi-speaker TTS model (e.g. XTTS). To be decided.
2. **Data:** a few minutes of clean speech from the target speaker, cleaned and
   segmented, with transcripts. Dataset to be decided.
3. **Preprocessing:** resample audio, trim silence, normalise loudness, split into short clips.
4. **Fine-tuning:** adapt the pretrained model to the target speaker, either by
   freezing most layers and training the last ones or with a lightweight method like LoRA.
5. **Inference:** synthesise new text in the cloned voice.

### Evaluation
- **Speaker similarity:** cosine similarity between speaker embeddings of real and generated audio.
- **Intelligibility:** word error rate from an ASR model on the generated speech.
- **Naturalness:** a small listening test (MOS).

### Open questions
- How much audio is enough for a good clone?
- Which layers are worth fine-tuning?
- Which dataset and base model to use?
