"""Assemble the two deployments from the repository.

    python deploy/deploy.py vercel <model-server-url>   -> deploy_out/vercel (static page; then: vercel deploy deploy_out/vercel --prod)
    python deploy/deploy.py space                      -> deploy_out/space  (then: hf upload <user>/<space> deploy_out/space . --repo-type space)

The page is voiceclone/webapp with its address meta tag pointing at the model server.
The Space is the package, the example clips, requirements and deploy/huggingface/*.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "deploy_out"


def vercel(api_url):
    out = BUILD / "vercel"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "voiceclone" / "webapp", out / "static")
    html = (out / "static" / "index.html").read_text(encoding="utf-8")
    tag = '<meta name="voiceclone-api" content="">'
    assert tag in html
    (out / "index.html").write_text(html.replace(tag, f'<meta name="voiceclone-api" content="{api_url.rstrip("/")}">'), encoding="utf-8")
    (out / "static" / "index.html").unlink()
    (out / "vercel.json").write_text('{\n  "cleanUrls": true,\n  "headers": [{"source": "/static/(.*)", "headers": [{"key": "Cache-Control", "value": "public, max-age=3600"}]}]\n}\n', encoding="utf-8")
    return out


def space():
    out = BUILD / "space"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in ["requirements.txt", "pyproject.toml", "LICENSE"]:
        shutil.copy(ROOT / name, out / name)
    shutil.copy(ROOT / "deploy" / "huggingface" / "Dockerfile", out / "Dockerfile")
    shutil.copy(ROOT / "deploy" / "huggingface" / "README.md", out / "README.md")
    shutil.copytree(ROOT / "voiceclone", out / "voiceclone", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "site" / "assets" / "audio", out / "site" / "assets" / "audio")
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    print(vercel(sys.argv[2]) if what == "vercel" else space())
