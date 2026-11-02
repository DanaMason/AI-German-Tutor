# 🇩🇪 German Voice Tutor — Local Edition

**100% free. No API keys. Runs entirely on your laptop.**

| Component | Model | Cost |
|-----------|-------|------|
| Speech → Text | faster-whisper (Whisper base/small) | Free, local |
| LLM Tutor | Ollama + gemma3:4b (or any model) | Free, local |
| Text → Speech | pyttsx3 (system TTS) | Free, built-in |

---

## Quick Start (5 steps)

### 1. Install Ollama
Download from **https://ollama.com** and install it.
It runs as a background service automatically after install.

### 2. Pull a German-capable LLM
```bash
ollama pull gemma3:4b        # recommended — fast, good German (~3 GB)
# OR
ollama pull llama3.2         # good alternative (~2 GB)
# OR
ollama pull mistral          # strong multilingual (~4 GB)
```

### 3. Install Python dependencies
```bash
pip install faster-whisper sounddevice soundfile numpy rich requests pyttsx3
```

**macOS** — if you get a PortAudio error:
```bash
brew install portaudio
```

**Linux:**
```bash
sudo apt install libportaudio2 libsndfile1 espeak
```

**Windows** — pyttsx3 uses SAPI5 (built-in), should work out of the box.

### 4. (Optional) Install a German TTS voice

pyttsx3 uses whatever voices your OS has installed. For better German:

- **macOS:** System Preferences → Accessibility → Spoken Content → Manage Voices → add "Anna" (German)
- **Windows:** Settings → Time & Language → Language → Add German → enable TTS
- **Linux:** `sudo apt install espeak-ng` (German included)

### 5. Run the tutor
```bash
python german_tutor_local.py
```

---

## Controls

| Key | Action |
|-----|--------|
| `ENTER` | Start recording (press again to stop and send) |
| `t` + ENTER | Type a message instead of speaking |
| `q` + ENTER | Quit |

---

## Configuration (top of script)

| Variable | Default | Notes |
|----------|---------|-------|
| `WHISPER_MODEL` | `"base"` | `tiny` · `base` · `small` · `medium` · `large-v3` |
| `WHISPER_DEVICE` | `"cpu"` | `"cuda"` if NVIDIA GPU |
| `OLLAMA_MODEL` | `"gemma3:4b"` | Any pulled model: `llama3.2`, `mistral`, `phi4` |
| `TTS_BACKEND` | `"pyttsx3"` | `"pyttsx3"` or `"kokoro"` |
| `TTS_RATE` | `165` | Speaking speed (words per minute) |

---

## Upgrading Models (optional)

**Better STT:** `WHISPER_MODEL = "small"` — noticeably better accuracy (~460 MB download)

**Better LLM:**
```bash
ollama pull phi4        # ~9 GB, very strong
ollama pull mistral     # ~4 GB, great multilingual
```

**Better TTS (Kokoro):**
```bash
pip install kokoro-onnx
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx
wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.json
```
Then set `TTS_BACKEND = "kokoro"`.

---

## Hardware Guide

| Config | RAM | Notes |
|--------|-----|-------|
| Whisper tiny + gemma3:4b | ~6 GB | Fast on most laptops |
| Whisper base + gemma3:4b | ~7 GB | Recommended |
| Whisper small + llama3.2 | ~8 GB | Good quality |
| Whisper medium + mistral | ~12 GB | High quality |

Apple Silicon Macs run all models fast via the Neural Engine automatically.

---

## Troubleshooting

**"Ollama is not running"** → run `ollama serve`

**"Model not found"** → run `ollama pull gemma3:4b`

**Mic not detected:**
```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
# Then add to top of script:
# sd.default.device = (INPUT_INDEX, OUTPUT_INDEX)
```

**Slow responses** → use `OLLAMA_MODEL = "llama3.2:3b"` or `"gemma3:1b"`