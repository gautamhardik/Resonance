"""Start the Voice Cloning Studio web app (code in voiceclone/app.py).

    pip install -e .          # once, from the repo root
    python week3/studio.py    # then open http://127.0.0.1:7860
"""
from voiceclone.app import MAX_UPLOAD, create_app

if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", server_port=7860, max_file_size=MAX_UPLOAD)
