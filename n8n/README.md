<div align="center">

# 🤖 n8n Video Automation Pipeline

[![n8n](https://img.shields.io/badge/n8n-Automation-EA4B71?style=for-the-badge&logo=n8n&logoColor=white)](https://n8n.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Media_Engine-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)](https://ffmpeg.org)

**An end-to-end, self-hosted n8n automation suite for downloading source videos (Douyin / Facebook), translating and generating AI voice-overs, rewriting social captions, burning subtitles, and auto-publishing to YouTube, TikTok, and Facebook.**

🎬 **[Auto-Download & Social Publishing Demo](https://youtu.be/L1PkjuMZFUI)** • 🎙️ **[AI Translation & Voice-over Demo](https://youtu.be/hOFfKV3Hjf4)**

</div>

> [!NOTE]
> **Standalone Automation Suite**: Everything in this `n8n/` directory is a self-contained cloud/VPS automation pipeline. It operates independently of the local DubDub (`pyvideotrans`) WebUI studio and does not modify or depend on the root application runtime.

---

## 🖼️ Architecture & Workflow Preview

### End-to-End Pipeline Architecture

<div align="center">
  <img width="880" alt="n8n Automation Pipeline Architecture" src="assets/n8n_pipeline_preview.png" />
</div>

### Multi-Platform Ingestion Canvas (`download-video`)

<div align="center">
  <img width="880" alt="n8n Multi-Source Video Download Workflow Canvas" src="assets/n8n_workflow_canvas.png" />
</div>

---

## 🎥 Live Demo Videos

| Demo | Link | Highlights |
| :--- | :--- | :--- |
| **Auto-Download & Multi-Platform Publishing** | [https://youtu.be/L1PkjuMZFUI](https://youtu.be/L1PkjuMZFUI) | Automated Douyin & Facebook video ingestion, metadata tracking, and scheduled social media publishing |
| **AI Video Translation & Voice-over** | [https://youtu.be/hOFfKV3Hjf4](https://youtu.be/hOFfKV3Hjf4) | Automated speech transcription, LLM translation, TTS voice synthesis, and FFmpeg subtitle burn-in |

---

## 📂 Directory Structure

```text
n8n/
├── README.md                        # Standalone documentation for the n8n pipeline
├── .gitignore                       # Local ignore rules for secrets and runtime artifacts
├── assets/                          # Architecture diagrams & workflow canvas screenshots
│   ├── n8n_pipeline_preview.png     # 3-stage pipeline architecture diagram
│   └── n8n_workflow_canvas.png      # n8n canvas preview (Douyin & Facebook download branches)
├── setup/                           # Self-hosted VPS infrastructure (Docker + Caddy + Supabase/S3)
│   ├── docker-compose.yml           # Container stack for custom n8n + Caddy reverse proxy
│   ├── Dockerfile                   # Custom n8n image with Python 3, FFmpeg, curl, and yt-dlp
│   ├── Caddyfile                    # Automatic HTTPS reverse proxy configuration
│   └── .env.example                 # Environment variable template (Postgres, S3, domain, paths)
├── workflows/                       # 10 production-ready n8n workflow JSON exports
│   ├── 43UcYNxgLe1cFhJO.json        # download-video
│   ├── translate_video.json         # translate_video
│   ├── 4ztsY8jthqi93eOg.json        # Rewrite Caption
│   ├── CRT2k3vvJYUgmhhh.json        # Tiktok_Upload
│   ├── 9V630z7TX1PtzYag.json        # Youtube_Upload
│   ├── OMkoDj41I7xhE4dh.json        # Facebook_Upload
│   ├── JJZrYXoUevCmr4Zj.json        # Tools / Backup WF
│   ├── M58qhLcPIQj3QfDj.json        # Tool/Backup Credential
│   ├── YIuFcDeRfySsfgYU.json        # Restore your workflows from GitHub
│   └── yrrGA1zqPuPnLSv1.json        # Restore your credentials from GitHub
└── code/                            # Container-side Python media processing scripts
    └── src/
        └── build_out.py             # Audio stitching, timing alignment, and FFmpeg subtitle burn-in
```

---

## 🚀 1. VPS Infrastructure Deployment (`setup/`)

The `setup/` folder provides a production-ready Docker Compose stack for running n8n on a Linux VPS:

- **`Dockerfile`**: Extends `n8nio/n8n:latest` with `ffmpeg`, `python3`, `py3-pip`, `curl`, and `yt-dlp`, pre-creating `/data/files` with `node:node` ownership.
- **`docker-compose.yml`**: Configures n8n with external PostgreSQL (e.g., Supabase Postgres), S3-compatible binary data storage, execution pruning, Caddy reverse proxy, and a host volume mount (`${VIDEO_PROCESS_HOST_PATH}:/data/video_process`) for the Python video engine.
- **`Caddyfile`**: Proxies `your-domain` to `n8n:5678` with automatic Let's Encrypt TLS certificates.
- **`.env.example`**: Template for encryption keys, Postgres credentials, S3 bucket settings, webhook domain, and host paths.

### Quick Deployment Steps

1. Copy the `n8n/code` contents to your VPS host path (default `/home/ubuntu/video_process`, mapped to `/data/video_process` inside the container).
2. Update `setup/Caddyfile` with your actual domain name.
3. Configure your `.env` file and launch the stack:

```bash
cd n8n/setup
cp .env.example .env
# Edit .env with your N8N_ENCRYPTION_KEY, Postgres, S3, and domain settings
docker compose up -d --build
```

> [!IMPORTANT]
> Never commit your populated `.env` file. Both the root `.gitignore` and `n8n/.gitignore` exclude `.env` files while keeping `.env.example` tracked.

---

## 🔄 2. Production Workflows (`workflows/`)

Workflow JSON filenames preserve their original n8n workflow IDs so they remain directly compatible with the automated GitHub Backup & Restore workflows (`JJZrYXoUevCmr4Zj.json` and `YIuFcDeRfySsfgYU.json`).

| File | Workflow Name | Nodes | Purpose |
| :--- | :--- | :---: | :--- |
| `43UcYNxgLe1cFhJO.json` | **download-video** | 65 | Receives webhooks, resolves Douyin (`X-Bogus` / `A-Bogus`) & Facebook links, uploads media to Google Drive, logs rows to Google Sheets, and posts Discord notifications. |
| `translate_video.json` | **translate_video** | 41 | Runs speech transcription, translates subtitle segments via Gemini / LLMs, synthesizes TTS audio chunks, and invokes `build_out.py` to render dubbed video. |
| `4ztsY8jthqi93eOg.json` | **Rewrite Caption** | 11 | Rewrites source titles/descriptions into platform-ready social captions and SEO hashtags using AI. |
| `CRT2k3vvJYUgmhhh.json` | **Tiktok_Upload** | 14 | Fetches processed videos and metadata from Google Sheets/Drive and publishes to TikTok. |
| `9V630z7TX1PtzYag.json` | **Youtube_Upload** | 30 | Automates YouTube / YouTube Shorts video uploads with generated titles, descriptions, and status updates. |
| `OMkoDj41I7xhE4dh.json` | **Facebook_Upload** | 52 | Publishes videos/Reels to Facebook Pages via Graph API and updates tracking sheets. |
| `JJZrYXoUevCmr4Zj.json` | **Tools / Backup WF** | 24 | Compares active n8n workflows against a GitHub repository and commits new or changed `<id>.json` exports. |
| `M58qhLcPIQj3QfDj.json` | **Tool/Backup Credential** | 25 | Exports encrypted n8n credentials to a private GitHub backup repository on schedule or demand. |
| `YIuFcDeRfySsfgYU.json` | **Restore your workflows from GitHub** | 9 | Reads workflow JSON backups from GitHub and recreates them in an n8n instance. |
| `yrrGA1zqPuPnLSv1.json` | **Restore your credentials from GitHub** | 11 | Restores backed-up credential files from GitHub into an n8n instance. |

### Importing & Adapting Workflows

1. In your n8n UI, create a new workflow and select **Import from File...** (or restore in bulk via `YIuFcDeRfySsfgYU.json`).
2. Rebind credentials for **Google Drive**, **Google Sheets**, **Discord**, **Gemini / LLM**, **YouTube / TikTok / Facebook**, and **GitHub** to your own accounts.
3. Replace sample Google Sheet document IDs, Google Drive folder URLs, Discord channel links, and the `Globals` node (`repo.owner`, `repo.name`, `repo.path`) in the Backup/Restore workflows with your own targets.

---

## 🎬 3. Video Processing Engine (`code/src/build_out.py`)

`code/src/build_out.py` runs inside the n8n container (mounted at `/data/video_process/src/build_out.py`) and requires only the Python 3 standard library plus `ffmpeg` / `ffprobe`:

- Reads segment timelines, translated text, and generated TTS chunk paths from `config_video.json`.
- Computes exact durations for raw PCM (`24000 Hz`, 16-bit mono) and encoded audio segments, stretching or padding audio chunks to align with subtitle timestamps.
- Burns styled subtitles onto the video stream (`libx264`, tuned for lightweight 2-vCPU VPS instances) and exports `out.mp4`.
