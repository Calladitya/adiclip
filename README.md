# 🎙️ PodClip AI
### Turn long-form podcasts into scroll-stopping vertical clips.

<p align="center">
  <strong>AI-assisted podcast clipping with intelligent highlights, speaker-aware framing, and animated captions.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/FFmpeg-Video%20Processing-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" />
</p>

<p align="center">
  <em>One long conversation. Multiple short-form moments. A smarter editing workflow.</em>
</p>

---

## ✨ What is PodClip AI?

PodClip AI is an AI-assisted video clipping application that transforms long podcast recordings into short-form, vertical videos ready for platforms like YouTube Shorts, Instagram Reels, and TikTok.

Instead of manually watching hours of footage, searching for interesting moments, cropping speakers, and adding captions, PodClip AI brings these steps into one processing pipeline.

It combines local speech recognition, intelligent highlight selection, face detection, speaker-aware reframing, and FFmpeg-based rendering to automate much of the editing workflow.

**The goal:** Reduce repetitive editing work while keeping the important moments, speakers, and context in focus.

---

## 🎬 The Workflow

<p align="center">
  <strong>From a full-length podcast to a collection of vertical clips.</strong>
</p>

```mermaid
flowchart TD
    A["🎥 Podcast Video<br/>YouTube URL or Upload"] --> B["🎙️ Speech Transcription<br/>faster-whisper"]
    B --> C["✨ Highlight Selection<br/>Local Heuristics / Gemini"]
    C --> D["👤 Face & Speaker Analysis<br/>OpenCV + YuNet"]
    D --> E["📐 Smart Reframing<br/>9:16 Composition"]
    E --> F["💬 Animated Captions"]
    F --> G["⚡ FFmpeg Rendering"]
    G --> H["📱 Downloadable Short Clips"]
```

Each stage contributes to the final clip, from identifying interesting speech segments to framing the right visual composition.

---

## 🚀 Features

| Feature | What it does |
|---|---|
| 🎥 Flexible Input | Accepts YouTube URLs and uploaded MP4, MOV, MKV, and AVI files. |
| 🎙️ Local Transcription | Uses faster-whisper with word-level timestamps. |
| 🧠 Smart Highlight Selection | Finds candidate moments using local heuristics or optional Gemini selection. |
| 👁️ Face Detection | Uses OpenCV and YuNet for face detection. |
| 🎯 Speaker-Aware Framing | Combines face detection and speaker activity cues to guide framing. |
| 📱 Vertical Video Generation | Produces 9:16 H.264/AAC clips. |
| 💬 Animated Captions | Adds synchronized captions to rendered clips. |
| 👥 Two-Speaker Layout | Supports split layouts for two-speaker compositions. |
| ⚡ Processing Modes | Choose Fast, Balanced, or High Quality processing. |
| ⏹️ Job Control | Supports cancellation during processing. |
| 📦 Batch Downloads | Download individual clips or a ZIP archive. |

---

## 🧠 What Makes It Interesting?

### 1. AI-Assisted Highlight Discovery

A long podcast can contain hours of conversation, but only some moments make compelling short clips.

PodClip AI uses:

- Local heuristic-based selection without requiring an API key.
- Optional Google Gemini selection for AI-assisted moment discovery.
- Word timestamps from transcription to support clip boundaries.

### 2. Speaker-Aware Video Framing

A vertical crop should not simply cut off the person speaking.

PodClip AI combines:

- Face detection using OpenCV YuNet.
- Speaker activity cues.
- Dynamic reframing.
- Two-speaker split layouts.

This helps adapt the composition to the people in the conversation.

### 3. Automated Caption Rendering

Speech is transformed into timestamped text and rendered into the final vertical video with animated captions.

### 4. Flexible Performance Modes

Different machines and video workloads need different processing trade-offs.

| Mode | Intended use |
|---|---|
| ⚡ Fast | Prioritize processing speed. |
| ⚖️ Balanced | Balance processing speed and output quality. |
| 🎬 High Quality | Prioritize output quality. |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core application |
| Streamlit | Interactive application UI |
| faster-whisper | Speech transcription |
| CTranslate2 | Optimized Whisper inference |
| Google Gemini SDK | Optional highlight selection |
| OpenCV | Computer vision and face detection |
| YuNet | Face detection model |
| FFmpeg | Video encoding and rendering |
| PyAV | Video and audio processing |
| yt-dlp | YouTube video ingestion |

---

## 🏗️ Project Architecture

```text
PodClip-AI/
│
├── app.py
│
├── core/
│   ├── video ingestion
│   ├── transcription
│   ├── highlight selection
│   ├── speaker-aware framing
│   ├── caption generation
│   ├── performance optimization
│   └── video rendering
│
├── models/
│   └── face_detection_yunet_2023mar.onnx
│
├── requirements.txt
├── packages.txt
├── Dockerfile
├── .env.example
└── .gitignore
```

**Important components:**

- `app.py` — Streamlit application entry point.
- `core/` — Processing pipeline and reusable application logic.
- `models/` — YuNet face detection model.
- `requirements.txt` — Python dependencies.
- `packages.txt` — Debian packages for Streamlit Community Cloud.
- `Dockerfile` — Linux container configuration.

Generated clips, temporary media, personal downloads, caches, and additional model checkpoints are excluded from Git.

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.12
- Git
- Internet connection for initial dependency/model downloads
- Sufficient disk space for video processing
- FFmpeg (bundled through `imageio-ffmpeg` on Windows; system FFmpeg preferred on Linux)

### 1. Clone the repository

```bash
git clone https://github.com/Calladitya/PodClip-AI.git
cd PodClip-AI
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

---

## 🔑 Optional Gemini Configuration

PodClip AI works with its local heuristic selection engine without an API key.

To enable optional Gemini-based selection:

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY = "your-api-key"
streamlit run app.py
```

**Linux / macOS:**

```bash
export GEMINI_API_KEY="your-api-key"
streamlit run app.py
```

For hosted deployments, configure `GEMINI_API_KEY` through the platform's secrets manager.

Never commit API keys or `.env` files.

---

## 🐳 Run with Docker

Build the image:

```bash
docker build -t podclip-ai .
```

Run the application:

```bash
docker run --rm -p 7860:7860 \
  -e GEMINI_API_KEY \
  -v podclip-downloads:/app/downloads \
  -v podclip-output:/app/output \
  -v podclip-temp:/app/temp \
  podclip-ai
```

Visit:

```text
http://localhost:7860
```

Named volumes preserve downloads, generated clips, and temporary data between container restarts.

---

## ☁️ Deployment

PodClip AI includes a Docker configuration for Linux container hosting and dependencies for Streamlit Community Cloud.

### Streamlit Community Cloud

1. Push the project to GitHub.
2. Create a Streamlit app using `app.py` as the entry point.
3. Use Python 3.12.
4. Configure optional Gemini credentials through Streamlit Secrets.
5. Verify dependency and system package installation.

**Deployment considerations:**

- Streamlit Community Cloud has a default 200 MB upload limit.
- Available CPU and memory are not guaranteed.
- Large video processing may exceed practical resource limits.

References:
- [Streamlit deployment dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Streamlit upload-size configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)

### Hugging Face Spaces

The application can also run using the Docker SDK.

Keep in mind that the documented CPU Basic runtime has 2 vCPU, 16 GB RAM, and 50 GB of non-persistent disk. Free Spaces may sleep when inactive.

References:
- [Spaces hardware](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces storage](https://huggingface.co/docs/hub/spaces-storage)
- [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

### Production Considerations

PodClip AI is currently a single-app Streamlit processing pipeline, not a multi-tenant job service.

Before making a public deployment:

- Add authentication and usage limits.
- Configure persistent storage and media retention.
- Protect uploaded videos and generated clips.
- Monitor CPU, memory, and disk usage.
- Consider the cost of software video encoding and transcription.

Do not expose confidential media through an unprotected public deployment.

---

## 🧪 Testing

The repository includes:

```text
test_pipeline.py
```

It performs a local integration check by generating a synthetic video and rendering a clip.

Run it after installing the dependencies and ensuring FFmpeg is available:

```bash
python test_pipeline.py
```

The test may create generated artifacts in project directories.

---

## 🔐 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | No | Enables optional Gemini-based moment selection. |

The local heuristic selection engine does not require this variable.

---

## 📌 Current Scope & Limitations

- Processing is CPU-intensive and depends on the available hardware.
- Initial transcription may require downloading the selected faster-whisper model.
- Generated media and cache files consume disk space.
- The application does not currently provide login, per-user quotas, or durable object storage.
- Production deployments need an explicit media-retention policy.

---

## 🗺️ Roadmap

Potential directions for future development:

- [ ] Background job processing for longer videos.
- [ ] Persistent clip history and project management.
- [ ] User authentication and isolated media storage.
- [ ] More caption customization options.
- [ ] Additional speaker-layout controls.
- [ ] Scalable processing infrastructure.

---

## 👨‍💻 Author

**Aditya Nath Tiwari**

B.Tech — Computer Science Engineering

[GitHub](https://github.com/Calladitya)

---

<p align="center">
  <strong>Built to make podcast repurposing smarter, faster, and more accessible.</strong>
  <br/>
  🎙️ PodClip AI
</p>
