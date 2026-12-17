"""Combine score CSVs into one results table and chart.

Usage:
    python week3/compare.py <scores_dir> <out_dir>
Reads real.csv, different_speakers.csv and one CSV per model (written by week3/score.py).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MODELS = {"xtts_v2": "XTTS-v2", "openvoice_v2": "OpenVoice V2", "melo_base": "MeloTTS base voice (no cloning)"}


def main(scores_dir, out_dir):
    scores_dir, out_dir = Path(scores_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(scores_dir / "real.csv")
    other = pd.read_csv(scores_dir / "different_speakers.csv")
    runs = pd.concat([pd.read_csv(scores_dir / f"{m}.csv") for m in MODELS if (scores_dir / f"{m}.csv").exists()])

    same_voice = real.sim_ref.mean()      # real recording vs the speaker's own reference
    diff_voice = other.sim.mean()         # real recordings of two different speakers
    table = runs.groupby(["model", "ref_s"])[["sim_ref", "sim_real", "wer"]].mean().reset_index()

    lines = ["| System | Reference | Similarity to reference | Similarity to real sentence | Word error rate |",
             "| :--- | :--- | ---: | ---: | ---: |",
             f"| Real recording (same speaker) | 10 s | {same_voice:.3f} | — | {real.wer.mean():.3f} |",
             f"| Real recording (different speaker) | — | {diff_voice:.3f} | — | — |"]
    for _, r in table.iterrows():
        ref = "—" if r.model == "melo_base" else f"{r.ref_s:.0f} s"
        lines.append(f"| {MODELS[r.model]} | {ref} | {r.sim_ref:.3f} | {r.sim_real:.3f} | {r.wer:.3f} |")
    (out_dir / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for m, label in MODELS.items():
        t = table[table.model == m]
        if t.empty:
            continue
        if m == "melo_base":
            ax[0].axhline(t.sim_ref.iloc[0], color="grey", ls=":", label=label)
            continue
        ax[0].plot(t.ref_s, t.sim_ref, "o-", label=label)
        ax[1].plot(t.ref_s, t.wer * 100, "o-", label=label)
    ax[0].axhline(same_voice, color="green", ls="--", label="real, same speaker")
    ax[0].axhline(diff_voice, color="red", ls="--", label="real, different speaker")
    ax[0].set(title="Speaker similarity (ECAPA cosine)", xlabel="Reference length (s)", ylabel="Cosine similarity",
              xticks=[3, 6, 10], ylim=(0, 1.0))
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    ax[1].axhline(real.wer.mean() * 100, color="green", ls="--", label="real recordings")
    ax[1].set(title="Word error rate (Whisper small.en)", xlabel="Reference length (s)", ylabel="WER (%)",
              xticks=[3, 6, 10], ylim=(0, 12))
    ax[1].legend(fontsize=8)
    fig.savefig(out_dir / "model_comparison.png", dpi=120)
    print(out_dir / "model_comparison.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
