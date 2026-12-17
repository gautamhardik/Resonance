"""Copy audio samples and figures into site/assets for the static showcase page.

For each speaker: the 10 s reference, the real recording of one test sentence, and the XTTS-v2
and OpenVoice V2 clones of that sentence. Clones are watermarked and tagged before publishing.

Usage:
    python week4/build_site_assets.py <eval_set_dir> <xtts_dir> <openvoice_dir> <site_dir>
"""
import shutil
import sys
from pathlib import Path

import librosa
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watermark  # noqa: E402

SPEAKERS = ["clb", "slt", "bdl", "rms"]
SENTENCE = "arctic_a0002"


def main(eval_dir, xtts_dir, ov_dir, site_dir):
    eval_dir, xtts_dir, ov_dir, site_dir = map(Path, (eval_dir, xtts_dir, ov_dir, site_dir))
    audio = site_dir / "assets" / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    for spk in SPEAKERS:
        shutil.copy(eval_dir / "refs" / f"{spk}_ref10s.wav", audio / f"{spk}_reference.wav")
        shutil.copy(eval_dir / "real" / f"{spk}_{SENTENCE}.wav", audio / f"{spk}_real.wav")
        for name, src in [("xtts", xtts_dir), ("openvoice", ov_dir)]:
            y, sr = librosa.load(src / spk / "ref10s" / f"{SENTENCE}.wav", sr=None, mono=True)
            model = "XTTS-v2" if name == "xtts" else "OpenVoice V2"
            watermark.save_tagged(audio / f"{spk}_{name}.wav", watermark.embed(y, sr), sr, model_name=model)
    figs = Path(__file__).resolve().parents[1] / "figures"
    for f in ["model_comparison.png", "compare_speakers.png"]:
        shutil.copy(figs / f, site_dir / "assets" / f)
    total = sum(p.stat().st_size for p in (site_dir / "assets").rglob("*") if p.is_file())
    print(f"assets: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:5])
