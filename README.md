> ## **[Try the replay demo in your browser](https://warutchotr.github.io/scam-call-detector/demo.html)**
>
> A static replay that runs on GitHub Pages: it plays the sample call and replays a recording of one real run of the pipeline (pyannote diarization, Whisper transcript, WangchanBERTa scam flags, Qwen3-1.7B warning), with each result appearing when it arrived in that run. The models are **not** running live in the browser. To run the real pipeline, see [Getting Started](#getting-started).

![Replay demo: live transcript, scam flags and the final warning](docs/assets/demo.gif)

# Scam Call Detector

An AI-powered real-time scam call detection system using Hybrid AI Pipeline (ASR + BERT + SLM).

## The Real-World Problem

Call center scam gangs are a growing threat in Thailand, impersonating trusted authorities such as banks, cyber police, and government officials. These fraudsters use psychological manipulation techniques to create a sense of urgency, pressuring victims into making hasty and costly decisions. In 2025 alone, over **20 thousand victims** were affected, resulting in total damages exceeding **฿22 billion**. This alarming trend underscores the urgent need for AI-powered real-time detection to protect users before they fall victim.

## System Architecture

![System Flow](static/flow/Local+Agent3.png)

The system operates in two modes:
- **Local Mode**: All AI models run on-device for privacy-first detection
- **Agent Mode**: Cloud-based AI Agent with RAG and external search for enhanced accuracy

### How It Works

1. **Audio Input** → The system captures the caller's voice from the phone speaker
2. **Voice Activity Detection** → Silero VAD segments the audio stream, detecting speech vs. silence
3. **Speech-to-Text** → Quantized distill-whisper-th ASR converts Thai speech to text in real-time
4. **Scam Classification** → Fine-tuned WangchanBERTa analyzes the text for scam patterns
5. **Alert Trigger** → If "SCAM" is detected **3 times**, Qwen3-1.7B generates a persuasive warning
6. **User Notification** → The system alerts the user with an explanation before they become a victim

### Why Not Use Large LLM Alone?

| Approach | Speed | Cost | Connectivity | Privacy |
|----------|-------|------|--------------|---------|
| **GPT-4 / Claude** | Slow (depends on Latency 3-30s) | Expensive (API cost) | Requires Internet | Have to send to server |
| **BERT + SLM** | Fast (~1.7s median per sentence) | Free (on-premise) | Works offline | Only in local |

Large LLMs are powerful but impractical for real-time on-device detection. Our hybrid approach combines the speed of BERT for pattern detection with the reasoning capability of a Small Language Model (SLM) for generating human-readable explanations—all running locally without API costs or internet dependency.

## Prerequisites

- Python 3.9+
- GPU with CUDA support (for Production mode)
- [Ollama](https://ollama.ai/) (for SLM)

## Project Structure

```
scam-call-detector/
├── app/
│   ├── __init__.py
│   ├── config.py           # Configuration settings
│   ├── models.py           # AI Models loader
│   ├── agent_graph.py      # LangGraph Agent
│   ├── pipeline_hybrid.py  # Main AI Pipeline
│   ├── text_utils.py       # Pure helpers: segment merging, verdict thresholds
│   └── main.py             # FastAPI server
├── static/
│   ├── audio/              # Audio files for demo
│   ├── css/
│   │   └── app.css         # Styles for both pages
│   ├── flow/               # Architecture diagrams
│   └── js/
│       ├── script.js       # Demo page: WebSocket client, transcript, verdicts
│       └── pitch.js        # Overview page: active nav link
├── templates/
│   ├── index.html          # Demo page
│   └── pitch.html          # Main presentation page
├── docs/                   # Static replay demo for GitHub Pages
│   ├── build_pages.py      # Builds _site/ from templates/ + static/
│   ├── replay/             # Recorded real run + WebSocket replay shim
│   └── assets/demo.gif     # README demo recording
├── tests/                  # Unit tests (standard library only)
├── requirements.txt
├── run_demo.bat
└── README.md
```

## Tests

```bash
python -m unittest discover -s tests -t . -v
```

The tests use only the standard library, so they run without torch, models or a GPU. They cover segment merging, verdict thresholds, the recorded replay data and the static site build.

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables
```bash
# Create .env file from template
cp .env.example .env

# Edit .env and fill in the correct values:
# - HF_TOKEN: Your Hugging Face token
# - CALLER_IDENTIFIER_PATH: Path to caller identifier model
# - SCAM_DETECTOR_PATH: Path to scam detector model
```

### 3. Prepare Audio Files
- Place audio files (`.wav`) in the `static/audio/` folder

### 4. Configure Settings
Set in `.env` (see `.env.example`) or as environment variables:
- `PITCH_ONLY=true` serves the pages without loading any model (the demo page won't analyze audio)
- `PITCH_ONLY=false` (default) loads all models; needs the fine-tuned WangchanBERTa folders, a GPU and Ollama with `qwen3:1.7b`
- If Hugging Face downloads fail behind a proxy and the models are already cached, set `HF_HUB_OFFLINE=1`

### 5. Run the Server
```bash
# Windows
run_demo.bat

# Or manually
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Open in Browser
Navigate to `http://localhost:8000`

## Features

- **Real-time WebSocket** - Background processing with live updates
- **Live Transcription** - Each segment appears with its SAFE / WAIT / SCAM verdict and confidence
- **Scam Warning** - After 3 SCAM verdicts, Qwen3-1.7B writes a warning with advice
- **Hybrid Detection** - BERT pattern detection + SLM reasoning
- **Privacy-First** - On-device AI processing option

## AI Models Used

| Model | Purpose | Size |
|-------|---------|------|
| **Silero VAD** | Voice Activity Detection | 2MB |
| **distill-whisper-th** | Speech-to-Text (Thai) | 0.2B (Quantized) |
| **WangchanBERTa** | Caller Identification & Scam Detection | 0.1B (Quantized) |
| **Qwen3-1.7B** | Explanation Generator | 1.7B |

## Performance Metrics

Measured on 21 December 2026 with `checkpoint-1930_best` on `benchmark.csv`: 291 labelled sentences of new scam patterns (163 SAFE, 128 SCAM). SCAM is the positive class.

| Metric | Score |
|--------|-------|
| Accuracy | 83.5% |
| Precision | 90.8% |
| Recall | 69.5% |
| F1-Score | 78.8% |

These are the raw classifier's predictions (SCAM when LABEL_1 wins). The live pipeline is stricter: it only counts a SCAM verdict when the score is at least 0.75 and treats 0.60 to 0.75 as WAIT. With that rule, the same 291 sentences give accuracy 79.7%, precision 91.6%, recall 59.4%, F1 72.0% (7 false alarms, 52 missed). A SCAM cutoff of 0.5 would give 83.5 / 90.8 / 69.5 / 78.8 at the cost of 2 more false alarms. Both are scored per sentence, without the context window that the live pipeline adds.

Confusion matrix (raw classifier): 154 SAFE correct, 9 SAFE flagged as SCAM, 39 SCAM missed, 89 SCAM caught. In short, few false alarms but about 3 in 10 scam sentences are missed.

An earlier version of this page listed 84% / 85% / 82% / 83% on 274 rows. Those numbers could not be reproduced, so they were replaced. Re-run the measurement with:

```bash
python scripts/eval_benchmark.py path/to/benchmark.csv path/to/checkpoint-1930_best
```

## Privacy

- All models can run locally on-device
- No audio data is sent to external servers
- NER masking for cloud mode to protect personal information
- PDPA compliant

## Notes

- **GPU** required for loading real models
- **Ollama** required for Qwen SLM
- Web demo uses audio file input instead of live microphone

## Contributors

- [GitHub Repository](https://github.com/suwapatsuw3/scam-call-detector)

## License

Built for KBTG Hackathon 2026
