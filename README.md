# Voice-Cloning_TL

A collaborative project exploring **Voice Cloning with Transfer Learning**.

## Overview

This repository serves as the shared codebase for experimenting with, fine-tuning, and evaluating voice cloning architectures using transfer learning (e.g., multi-speaker TTS and XTTS fine-tuning workflows).

> **Note:** The `main` branch currently holds the repository setup and contribution guidelines while contributors onboard and build out features on their individual branches.

## Current Repository Contents

- [`README.md`](README.md) — Project overview and workflow summary
- [`Contribute.md`](Contribute.md) — Step-by-step fork, branch, and pull request instructions

## Planned Areas of Work

- **Dataset Preparation & Preprocessing** — Audio cleaning, segmentation, transcription alignment, and speaker embedding extraction
- **Transfer Learning & Fine-Tuning** — Adapting pretrained voice cloning / TTS models to target speakers with limited reference audio
- **Synthesis & Evaluation** — Generating cloned speech samples and evaluating speaker similarity and audio quality

## Contributing

This repository uses a two-stage fork-and-branch workflow. See [`Contribute.md`](Contribute.md) for full commands and details:

1. **First PR (`main`)**: Fork the repository, create a branch named after your GitHub username (`<your-username>`), push your initial changes to `origin`, and open a PR against `main` in `kkBansal1503/Voice-Cloning_TL`.
2. **Subsequent PRs (`<your-username>`)**: Once a mentor creates your personal `<your-username>` branch in `upstream`, fetch `upstream`, branch off `upstream/<your-username>`, and open all future PRs against `<your-username>` (never `main`).
