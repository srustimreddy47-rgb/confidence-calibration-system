---
title: Confidence Calibration Framework
emoji: 🎯
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
license: mit
---

# Confidence Calibration Framework

When a classifier says it is 90% confident, is it right 90% of the time?

This Space runs the full stack — FastAPI plus the React client — from the repository's root
`Dockerfile`.

## Deploying

1. Create a **Docker** Space on Hugging Face.
2. Copy this file to the Space repo as `README.md` (the YAML block above is what configures it).
3. Push the project:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-hf-username>/calibration-framework
   git push space main
   ```

4. Optional: add `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` under **Settings → Repository secrets**
   to enable generated executive summaries. Without one the app falls back to the deterministic
   explanation and everything else works.

## Streamlit instead

For a Streamlit Space, set `sdk: streamlit` and `app_file: dashboard/app.py`, and drop
`app_port`.
