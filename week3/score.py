"""Score cloned speech against the speakers' real recordings.

For every generated clip it computes:
  sim_real   cosine similarity between ECAPA speaker embeddings of the clone and of the
             speaker's real recording of the same sentence (1 = same voice)
  sim_ref    the same, against the reference audio the clone was made from
  wer        word error rate of a Whisper transcript against the sentence text (0 = perfect)
It also scores the real recordings themselves, as an upper bound, and real recordings of
other speakers, as a "different voice" baseline.

Usage:
    python week3/score.py <eval_set_dir> <outputs_dir> <model_name> <out_csv>
<outputs_dir> holds <speaker>/ref<N>s/<id>.wav (the layout the Week 2 notebooks write).
"""
import re
import sys
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import torch
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

SPEAKERS = ["clb", "slt", "bdl", "rms"]
REF_LENGTHS = [3, 6, 10]

torch.set_num_threads(4)
ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir="pretrained_models/spkrec-ecapa-voxceleb",
                                       run_opts={"device": "cpu"})
whisper = WhisperModel("small.en", device="cpu", compute_type="int8")
_cache = {}


def embed(path):
    """ECAPA speaker embedding (the model expects 16 kHz audio)."""
    path = str(path)
    if path not in _cache:
        y, _ = librosa.load(path, sr=16000, mono=True)
        with torch.no_grad():
            e = ecapa.encode_batch(torch.from_numpy(y).unsqueeze(0)).squeeze()
        _cache[path] = torch.nn.functional.normalize(e, dim=0)
    return _cache[path]


def cos(a, b):
    return float(torch.dot(embed(a), embed(b)))


def normalise(text):
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return " ".join(text.split())


def transcribe(path):
    segments, _ = whisper.transcribe(str(path), beam_size=5, language="en")
    return " ".join(s.text for s in segments)


def main(eval_dir, out_dir, model, out_csv):
    eval_dir, out_dir = Path(eval_dir), Path(out_dir)
    tests = pd.read_csv(eval_dir / "tests.csv")
    rows = []

    def score(kind, spk, ref_s, tid, text, clip, ref=None):
        hyp = transcribe(clip)
        rows.append({
            "model": kind, "speaker": spk, "ref_s": ref_s, "id": tid,
            "sim_real": cos(clip, eval_dir / "real" / f"{spk}_{tid}.wav"),
            "sim_ref": cos(clip, ref) if ref else np.nan,
            "wer": jiwer.wer(normalise(text), normalise(hyp)),
            "hyp": hyp.strip(),
        })

    for spk in SPEAKERS:
        for _, t in tests.iterrows():
            tid, text = t["id"], t["text"]
            # Upper bound: the real recording against the speaker's own 10 s reference.
            if model == "real":
                score("real", spk, 0, tid, text, eval_dir / "real" / f"{spk}_{tid}.wav",
                      eval_dir / "refs" / f"{spk}_ref10s.wav")
                continue
            for n in REF_LENGTHS:
                clip = out_dir / spk / f"ref{n}s" / f"{tid}.wav"
                if clip.exists():
                    score(model, spk, n, tid, text, clip, eval_dir / "refs" / f"{spk}_ref{n}s.wav")
        print(spk, "done", flush=True)

    df = pd.DataFrame(rows)

    if model == "real":
        # Different-voice baseline: each real clip against other speakers' real clip of the same sentence.
        other = []
        for a in SPEAKERS:
            for b in SPEAKERS:
                if a < b:
                    for tid in tests["id"]:
                        other.append({"pair": f"{a}-{b}", "sim": cos(eval_dir / "real" / f"{a}_{tid}.wav",
                                                                      eval_dir / "real" / f"{b}_{tid}.wav")})
        pd.DataFrame(other).to_csv(Path(out_csv).with_name("different_speakers.csv"), index=False)

    df.to_csv(out_csv, index=False)
    print(df.groupby(["speaker", "ref_s"])[["sim_real", "sim_ref", "wer"]].mean().round(3).to_string())
    print("overall:", df[["sim_real", "sim_ref", "wer"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:5])
