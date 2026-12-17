"""Check the watermark on real clones: is it found, is it inaudible, does it change the voice,
and does it survive simple edits?

Usage:
    python week4/test_watermark.py <xtts_outputs_dir> <eval_set_dir> <out_csv>
Uses the XTTS-v2 clones made from 10 s references (40 clips).
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from speechbrain.inference.speaker import EncoderClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watermark  # noqa: E402

ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                       savedir="pretrained_models/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"})


def emb(y16):
    with torch.no_grad():
        return torch.nn.functional.normalize(ecapa.encode_batch(torch.from_numpy(y16).unsqueeze(0)).squeeze(), dim=0)


def main(out_dir, eval_dir, out_csv):
    rng = np.random.default_rng(0)
    rows = []
    for clip in sorted(Path(out_dir).glob("*/ref10s/*.wav")):
        spk = clip.parts[-3]
        y, sr = librosa.load(clip, sr=None, mono=True)
        w = watermark.embed(y, sr)
        ref16, _ = librosa.load(Path(eval_dir) / "refs" / f"{spk}_ref10s.wav", sr=16000)
        e_ref = emb(ref16)
        y16, w16 = librosa.resample(y, orig_sr=sr, target_sr=16000), librosa.resample(w, orig_sr=sr, target_sr=16000)

        noise = rng.normal(size=w.shape).astype(np.float32)
        noise *= np.sqrt(np.mean(w ** 2) / 10 ** (30 / 10)) / np.sqrt(np.mean(noise ** 2))  # 30 dB SNR
        tests = {
            "clean": detect_pair(y, w, sr),
            "resampled_16k": detect_pair(y16, w16, 16000),
            "noise_30dB": detect_pair(y + noise, w + noise, sr),
            "quieter_6dB": detect_pair(y * 0.5, w * 0.5, sr),
        }
        row = {"speaker": spk, "id": clip.stem,
               "wm_snr_db": 10 * np.log10(np.sum(y ** 2) / np.sum((w - y) ** 2)),
               "sim_ref_before": float(torch.dot(emb(y16), e_ref)),
               "sim_ref_after": float(torch.dot(emb(w16), e_ref))}
        for name, (p_plain, p_wm, id_ok) in tests.items():
            row[f"{name}_p_plain"], row[f"{name}_p_wm"], row[f"{name}_id_ok"] = p_plain, p_wm, id_ok
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print(f"clips: {len(df)}  watermark SNR (dB): median {df.wm_snr_db.median():.1f}, min {df.wm_snr_db.min():.1f}")
    print(f"speaker similarity to reference: before {df.sim_ref_before.mean():.3f}, after {df.sim_ref_after.mean():.3f}")
    for name in ["clean", "resampled_16k", "noise_30dB", "quieter_6dB"]:
        print(f"{name:14} detected {np.mean(df[f'{name}_p_wm'] > 0.5) * 100:5.1f}% (mean p {df[f'{name}_p_wm'].mean():.3f}) | "
              f"ID correct {df[f'{name}_id_ok'].mean() * 100:5.1f}% | false alarms on unmarked {np.mean(df[f'{name}_p_plain'] > 0.5) * 100:5.1f}%")


def detect_pair(plain, marked, sr):
    p_plain, _ = watermark.detect(plain, sr)
    p_wm, id_ok = watermark.detect(marked, sr)
    return p_plain, p_wm, id_ok


if __name__ == "__main__":
    main(*sys.argv[1:4])
