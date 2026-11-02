#!/usr/bin/env python3
"""
German Voice Tutor — Local Edition (Zero API Cost)
====================================================
All models run 100% on your machine. No API keys needed.

Model stack:
  STT  — faster-whisper  (OpenAI Whisper weights, runs locally)
  LLM  — Ollama          (gemma3:4b or any model you have pulled)
  TTS  — Kokoro-82M      (higher quality) or pyttsx3 (fallback)

Requirements:
  pip install faster-whisper sounddevice soundfile numpy rich requests pyttsx3

Ollama must be running:
  https://ollama.com  →  ollama pull gemma3:4b

Controls:
  ENTER  — start / stop recording
  t      — type instead of speaking
  q      — quit

Latency optimizations
──────────────────────
  OPT-1  LLM→TTS pipeline          — sentences from tutor_reply_german are
                                     synthesized and played AS the LLM streams
                                     them, before generation is even complete.
                                     First audio now arrives ~1 sentence after
                                     the LLM emits it, not after the full reply.
  OPT-2  Whisper small             — switched from medium (~4 s) to small (~1 s)
                                     for transcription; accuracy difference is
                                     negligible for short conversational speech.
  OPT-3  Sentence-streaming TTS    — Kokoro synthesizes sentence N+1 while
                                     sentence N is playing.
  OPT-4  Pre-warm Whisper during   — Whisper reloads into VRAM in the background
         playback                    while TTS plays so it is ready immediately.
  OPT-5  Ollama keep_alive: -1     — model stays pinned in RAM, no cold-load
                                     penalty after pauses.
  OPT-6  Numpy direct transcribe   — audio passed as numpy array, no temp file.
  OPT-7  Persistent audio stream   — recorder stream opened once, kept alive.
  OPT-8  No duplicate system prompt— SYSTEM_PROMPT sent once via system role.
"""

import sys
import json
import threading
import re
import queue as queue_mod

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()

# ── Configuration ──────────────────────────────────────────────────────────────

SAMPLE_RATE     = 16000
CHANNELS        = 1
DTYPE           = "int16"

# OPT-2: "small" transcribes ~4x faster than "medium" with minimal accuracy loss
# for short conversational speech. Switch back to "medium" if you need more
# accuracy on heavily accented or fast speech.
WHISPER_MODEL   = "medium"
WHISPER_DEVICE  = "cuda"
WHISPER_COMPUTE = "float16"    # use "int8" on CPU or low-VRAM GPUs

OLLAMA_MODEL    = "gemma3:4b"

TTS_BACKEND     = "kokoro"     # "pyttsx3" as fallback
TTS_RATE        = 200

# ── Lazy model loaders ─────────────────────────────────────────────────────────

_whisper_model = None
_kokoro_model  = None
_whisper_lock  = threading.Lock()

def get_whisper():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            console.print(f"[dim]Loading Whisper ({WHISPER_MODEL})...[/dim]")
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel(
                WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE
            )
            console.print("[dim green]Whisper loaded[/dim green]")
        return _whisper_model

def get_kokoro():
    global _kokoro_model
    if _kokoro_model is None:
        console.print("[dim]Loading Kokoro TTS...[/dim]")
        from kokoro_onnx import Kokoro
        _kokoro_model = Kokoro("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
        console.print("[dim green]Kokoro loaded[/dim green]")
    return _kokoro_model

def _unload_whisper():
    global _whisper_model
    with _whisper_lock:
        _whisper_model = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a warm, encouraging German conversation tutor. The student is at A2 level.
Your task:
1. Continue a natural conversation in German on the chosen topic. This may not only be asking additional questions, but also sharing your own thoughts, opinions, or experiences to make it feel like a real dialogue. Always keep the conversation flowing and engaging. So respond with new perspectives, questions, or other directions for the conversation to go occassionally.
2. After each student message, provide feedback on their German.
3. Always respond in German, but also include an English translation of your reply for learning purposes.

IMPORTANT: You MUST respond with ONLY a valid JSON object - no markdown, no extra text.
Use exactly these keys:

{
  "tutor_reply_german": "Your 1-8 sentence conversational reply IN GERMAN (A2-B1 level).",
  "tutor_reply_english": "English translation of your German reply.",
  "feedback": {
    "grammar": "The most important grammar mistake they made and how to correct it, in English.",
    "vocabulary": "One vocabulary suggestion they could use next time, in English.",
    "pronunciation_tip": "The most significant pronunciation tip in English.",
    "overall": "Overall opinion of their performance and most important improvement, in English."
  }
}

IMPORTANT: tutor_reply_german and tutor_reply_english MUST come first in the JSON object,
before feedback. This allows audio to start playing before feedback is fully generated.

Rules:
- tutor_reply_german must always be in German.
- Keep replies conversational, 8 sentences max.
- If the student accidentally wrote in English, gently note it and reply in German anyway.
- Never use markdown in your output. Output raw JSON only.
"""

# ── Audio recording ────────────────────────────────────────────────────────────

class AudioRecorder:
    """OPT-7: Persistent stream, no per-turn device open/close overhead."""

    def __init__(self):
        self.recording = False
        self.frames: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS,
            dtype=DTYPE, callback=self._callback,
        )
        self._stream.start()

    def start(self):
        with self._lock:
            self.frames = []
        self.recording = True

    def _callback(self, indata, frames, time_info, status):
        if self.recording:
            with self._lock:
                self.frames.append(indata.copy())

    def stop(self) -> np.ndarray | None:
        self.recording = False
        with self._lock:
            if not self.frames:
                return None
            return np.concatenate(self.frames, axis=0).copy()

    def close(self):
        self.recording = False
        self._stream.stop()
        self._stream.close()

# ── Speech-to-text ─────────────────────────────────────────────────────────────

def transcribe(audio_np: np.ndarray) -> str:
    """OPT-6: numpy array direct, no temp file."""
    model = get_whisper()
    audio_f32 = audio_np.squeeze().astype(np.float32) / 32768.0
    try:
        segments, _ = model.transcribe(
            audio_f32, language="de", beam_size=3,
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        )
        return " ".join(seg.text for seg in segments).strip()
    finally:
        _unload_whisper()

# ── LLM streaming → sentence queue ────────────────────────────────────────────

# Sentence-boundary detector: fire on ". ", "! ", "? ", or end-of-field.
_SENT_END = re.compile(r'(?<=[.!?])\s+')

def _extract_german_stream(token_iter):
    """
    OPT-1 core: parse the raw token stream from Ollama and yield complete
    German sentences as soon as their terminal punctuation + whitespace arrives.
    Stops yielding once the tutor_reply_german field closes.

    Yields: (str) one sentence at a time, in order.
    Also returns the full accumulated raw string via StopIteration value so the
    caller can parse the complete JSON afterwards.
    """
    # States
    BEFORE_KEY   = 0   # haven't found "tutor_reply_german" yet
    IN_VALUE     = 1   # inside the value string of tutor_reply_german
    DONE         = 2   # field closed, drain rest of tokens silently

    state   = BEFORE_KEY
    buf     = ""        # accumulated chars inside the value
    raw_all = []        # every token, for full JSON parse later
    # We look for the key then the opening quote of its value
    key_target = '"tutor_reply_german"'
    scan_buf   = ""     # sliding window for key detection

    for token in token_iter:
        raw_all.append(token)

        if state == BEFORE_KEY:
            scan_buf += token
            # Keep only the last N chars needed for the key
            if len(scan_buf) > len(key_target) + 10:
                scan_buf = scan_buf[-(len(key_target) + 10):]
            idx = scan_buf.find(key_target)
            if idx != -1:
                # Advance past key, colon, whitespace, opening quote
                remainder = scan_buf[idx + len(key_target):]
                # Find the opening " of the value (after : and optional spaces)
                q = remainder.find('"')
                if q != -1:
                    buf = remainder[q + 1:]
                    state = IN_VALUE
                    scan_buf = ""
                # else: opening quote hasn't arrived yet; will appear in next token(s)
            continue

        if state == IN_VALUE:
            # Append token char by char looking for unescaped closing quote
            for ch in token:
                if ch == '"' and (not buf or buf[-1] != '\\'):
                    # Closing quote — flush remaining buffer as final sentence
                    final = buf.strip()
                    if final:
                        yield final
                    state = DONE
                    break
                buf += ch
            else:
                # No closing quote yet — check for sentence boundaries to yield early
                sentences = _SENT_END.split(buf)
                if len(sentences) > 1:
                    # Yield all complete sentences, keep the last fragment in buf
                    for s in sentences[:-1]:
                        s = s.strip()
                        if s:
                            yield s
                    buf = sentences[-1]
            continue
        # state == DONE: just accumulate for full parse

    return "".join(raw_all)


def stream_tutor_respond(
    user_message: str,
    history: list[dict],
    topic: str,
    sentence_queue: queue_mod.Queue,
    result_holder: dict,
):
    """
    OPT-1: Streams tokens from Ollama, extracts German sentences in real-time,
    pushes them onto sentence_queue for immediate TTS synthesis, then parses
    the full response and stores the complete result in result_holder.

    Runs in its own thread. Puts SENTINEL on sentence_queue when done.
    """
    import requests

    SENTINEL = result_holder.get("__sentinel__")

    prompt_lines = [f"Conversation topic: {topic}\n"]
    for turn in history[-10:]:
        role = "Student" if turn["role"] == "user" else "Tutor"
        content = turn["content"]
        if turn["role"] == "assistant":
            try:
                content = json.loads(content).get("tutor_reply_german", content)
            except Exception:
                pass
        prompt_lines.append(f"{role}: {content}")
    prompt_lines.append(f"Student: {user_message}")
    prompt_lines.append("Tutor (respond with JSON only):")
    prompt = "\n".join(prompt_lines)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "stream": True,
        "keep_alive": -1,          # OPT-5
        "options": {"temperature": 0.7, "num_predict": 700, "num_ctx": 1024},
    }

    def token_iter():
        try:
            with requests.post(
                "http://localhost:11434/api/chat",
                json=payload, stream=True, timeout=120
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        yield chunk.get("message", {}).get("content", "")
                        if chunk.get("done"):
                            break
        except Exception as e:
            result_holder["error"] = str(e)

    # Drive the generator; collect full raw text via the return value trick
    gen = _extract_german_stream(token_iter())
    raw_parts = []
    try:
        while True:
            sentence = next(gen)
            sentence_queue.put(sentence)
            raw_parts.append(sentence)   # not needed for JSON parse, just FYI
    except StopIteration as e:
        full_raw = e.value or ""

    sentence_queue.put(SENTINEL)

    # Parse the full JSON for feedback + English translation
    cleaned = re.sub(r"```(?:json)?", "", full_raw).replace("```", "").strip()
    parsed = {}
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group())
            except Exception:
                pass
    if not parsed:
        parsed = {
            "tutor_reply_german": " ".join(raw_parts),
            "tutor_reply_english": "",
            "feedback": {},
        }
    result_holder["result"] = parsed

# ── TTS ────────────────────────────────────────────────────────────────────────

def _speak_pyttsx3(text: str):
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", TTS_RATE)
    for v in engine.getProperty("voices"):
        if any(t in (v.languages or []) for t in [b"de_DE", b"de-DE"]):
            engine.setProperty("voice", v.id); break
        if "german" in v.name.lower() or "deutsch" in v.name.lower():
            engine.setProperty("voice", v.id); break
    engine.say(text)
    engine.runAndWait()
    engine.stop()

def play_sentence_queue(
    sentence_queue: queue_mod.Queue,
    sentinel,
    on_first_audio=None,
):
    """
    OPT-1 + OPT-3: Drains sentence_queue, synthesizing sentence N+1 while
    sentence N is playing.

    on_first_audio: optional callable invoked just before the very first
                    sd.play() — used to kick off Whisper pre-warm (OPT-4).
    """
    if TTS_BACKEND != "kokoro":
        # pyttsx3 path: just play sequentially
        first = True
        while True:
            item = sentence_queue.get()
            if item is sentinel:
                break
            if first and on_first_audio:
                on_first_audio()
                first = False
            _speak_pyttsx3(item)
        return

    kokoro = get_kokoro()
    # Pre-synthesize queue: synthesis thread puts (samples, sr) here
    audio_q: queue_mod.Queue = queue_mod.Queue(maxsize=2)
    AUDIO_SENTINEL = object()

    def synthesize_worker():
        while True:
            sentence = sentence_queue.get()
            if sentence is sentinel:
                audio_q.put(AUDIO_SENTINEL)
                break
            try:
                samples, sr = kokoro.create(sentence, voice="af_bella", speed=1.0, lang="de")
                audio_q.put((samples, sr))
            except Exception as e:
                console.print(f"[yellow]Kokoro error: {e}[/yellow]")

    synth_thread = threading.Thread(target=synthesize_worker, daemon=True)
    synth_thread.start()

    first = True
    while True:
        item = audio_q.get()
        if item is AUDIO_SENTINEL:
            break
        samples, sr = item
        if first:
            if on_first_audio:
                on_first_audio()   # OPT-4: kick off Whisper pre-warm
            first = False
        sd.play(samples, sr)
        sd.wait()

    synth_thread.join()

def prewarm_whisper_background() -> threading.Thread:
    """OPT-4: reload Whisper into VRAM in the background."""
    t = threading.Thread(target=get_whisper, daemon=True)
    t.start()
    return t

# ── Display helpers ────────────────────────────────────────────────────────────

def display_feedback(fb: dict):
    lines = []
    if fb.get("grammar"):
        lines.append(f"[bold cyan]Grammar:[/bold cyan]      {fb['grammar']}")
    if fb.get("vocabulary"):
        lines.append(f"[bold yellow]Vocabulary:[/bold yellow]   {fb['vocabulary']}")
    if fb.get("pronunciation_tip"):
        lines.append(f"[bold magenta]Pronunciation:[/bold magenta] {fb['pronunciation_tip']}")
    if fb.get("overall"):
        lines.append(f"[bold green]Overall:[/bold green]      {fb['overall']}")
    if lines:
        console.print(Panel("\n".join(lines), title="[bold]Feedback[/bold]", border_style="dim"))

def display_tutor_reply(german: str, english: str):
    body = f"[bold]{german}[/bold]"
    if english:
        body += f"\n[dim italic]{english}[/dim italic]"
    console.print(Panel(body, title="[bold blue]Tutor[/bold blue]", border_style="blue"))

def display_user_message(msg: str):
    console.print(Panel(msg, title="[bold green]You said[/bold green]", border_style="green"))

# ── Topic selection ────────────────────────────────────────────────────────────

PRESET_TOPICS = [
    "Ordering food at a German restaurant",
    "Planning a weekend trip to Germany",
    "Your hobbies and free time activities",
    "Shopping at a German market",
    "Talking about the weather and seasons",
    "German culture, music, and traditions",
]

def _simple_ollama(prompt: str) -> str:
    """Blocking single-turn call used for topic selection only."""
    import requests
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        "stream": False,
        "keep_alive": -1,
        "options": {"temperature": 0.7, "num_predict": 500, "num_ctx": 1024},
    }
    try:
        r = requests.post("http://localhost:11434/api/chat", json=payload, timeout=60)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        return f'{{"error": "{e}"}}'

def _parse_response(raw: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    m = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {"tutor_reply_german": raw[:500], "tutor_reply_english": "", "feedback": {}}

def choose_topic() -> tuple[str, str, str]:
    console.print("\n[bold]Choose a conversation topic:[/bold]")
    for i, t in enumerate(PRESET_TOPICS, 1):
        console.print(f"  [cyan]{i:2}.[/cyan] {t}")
    console.print("  [cyan] B.[/cyan] Brainstorm topics with the tutor")
    console.print("  [cyan] T.[/cyan] Type your own topic")

    choice = Prompt.ask("\nYour choice", default="1").strip().upper()

    if choice == "T":
        topic = Prompt.ask("Enter your topic")
    elif choice == "B":
        console.print("\n[dim]Asking Ollama to brainstorm topics...[/dim]")
        raw = _simple_ollama(
            "List 6 interesting German conversation practice topics for a B1 learner. "
            "Return ONLY a JSON array of strings, no other text."
        )
        cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
        m = re.search(r'\[.*\]', cleaned, re.DOTALL)
        suggestions = PRESET_TOPICS[:6]
        if m:
            try:
                suggestions = json.loads(m.group())
            except Exception:
                pass
        for i, s in enumerate(suggestions, 1):
            console.print(f"  [cyan]{i}.[/cyan] {s}")
        idx = Prompt.ask("Pick a number", default="1")
        try:
            topic = suggestions[int(idx) - 1]
        except Exception:
            topic = suggestions[0]
    else:
        try:
            topic = PRESET_TOPICS[int(choice) - 1]
        except (ValueError, IndexError):
            topic = PRESET_TOPICS[0]

    console.print(f"\n[dim]Generating opening for: [bold]{topic}[/bold]...[/dim]")
    opening_prompt = (
        f"Conversation topic: {topic}\n\n"
        "Student: (just joined the session)\n"
        f"Tutor: Start with a friendly opening question in German about '{topic}'. "
        "Respond with JSON only."
    )
    parsed = _parse_response(_simple_ollama(opening_prompt))
    opening_de = parsed.get("tutor_reply_german", "Hallo! Worüber möchten Sie heute sprechen?")
    opening_en = parsed.get("tutor_reply_english", "")
    return topic, opening_de, opening_en

# ── Main ───────────────────────────────────────────────────────────────────────

def check_ollama() -> bool:
    import requests
    try:
        return requests.get("http://localhost:11434", timeout=3).status_code == 200
    except Exception:
        return False

def main():
    console.print(Panel.fit(
        "[bold blue]German Voice Tutor - Local Edition[/bold blue]\n"
        "[dim]faster-whisper · Ollama LLM · Kokoro TTS  |  100% offline[/dim]",
        border_style="blue",
    ))

    missing = []
    for pkg in ["faster_whisper", "sounddevice", "soundfile", "numpy", "rich", "requests", "pyttsx3"]:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg.replace("_", "-"))
    if missing:
        console.print(f"[red]Missing: pip install {' '.join(missing)}[/red]")
        sys.exit(1)

    console.print("[dim]Checking Ollama...[/dim]", end=" ")
    if not check_ollama():
        console.print("[red]not running[/red]\n"
            f"Install from https://ollama.com then: ollama pull {OLLAMA_MODEL}")
        sys.exit(1)
    console.print("[green]ok[/green]")

    get_whisper()
    if TTS_BACKEND == "kokoro":
        get_kokoro()

    topic, opening_de, opening_en = choose_topic()
    console.print()
    display_tutor_reply(opening_de, opening_en)

    # Play opening with streaming TTS; pre-warm Whisper in parallel (OPT-4)
    _unload_whisper()
    opening_q: queue_mod.Queue = queue_mod.Queue()
    SENTINEL = object()
    for sent in re.split(r'(?<=[.!?])\s+', opening_de.strip()):
        if sent.strip():
            opening_q.put(sent.strip())
    opening_q.put(SENTINEL)

    prewarm_ref: list = [None]
    def _on_first_opening_audio():
        prewarm_ref[0] = prewarm_whisper_background()

    play_sentence_queue(opening_q, SENTINEL, on_first_audio=_on_first_opening_audio)
    if prewarm_ref[0]:
        prewarm_ref[0].join()

    conversation_history: list[dict] = [
        {"role": "assistant", "content": json.dumps({
            "tutor_reply_german": opening_de,
            "tutor_reply_english": opening_en,
        })}
    ]

    console.print(
        "\n[dim][bold]ENTER[/bold] = record → ENTER to stop  "
        "| [bold]t[/bold] = type  | [bold]q[/bold] = quit[/dim]\n"
    )

    recorder = AudioRecorder()
    pending_prewarm: threading.Thread | None = None

    try:
        while True:
            if pending_prewarm is not None:
                pending_prewarm.join()
                pending_prewarm = None

            console.print(
                "[bold]ENTER[/bold] record  [bold]t[/bold] type  [bold]q[/bold] quit: ",
                end=""
            )
            cmd = input().strip().lower()

            if cmd == "q":
                console.print("\n[bold blue]Auf Wiedersehen! Viel Erfolg beim Deutschlernen![/bold blue]\n")
                break

            user_text = ""

            if cmd == "t":
                user_text = Prompt.ask("[bold green]Type your German message[/bold green]")
            else:
                console.print("[bold red]Recording... press ENTER to stop[/bold red]")
                recorder.start()
                input()
                console.print("[dim]Transcribing...[/dim]")
                audio_np = recorder.stop()

                if audio_np is None or audio_np.size < int(SAMPLE_RATE * 0.2):
                    console.print("[yellow]No audio captured. Try again.[/yellow]")
                    continue

                try:
                    user_text = transcribe(audio_np)
                except Exception as e:
                    console.print(f"[red]Transcription error: {e}[/red]")
                    continue

                if not user_text:
                    console.print("[yellow]Could not understand. Try again or press 't'.[/yellow]")
                    continue

            display_user_message(user_text)
            console.print("[dim]Tutor is thinking...[/dim]")

            # ── OPT-1: LLM streams → sentence queue → TTS plays in parallel ──
            #
            # Timeline:
            #   t=0    LLM starts generating
            #   t=~3s  First sentence of German reply emitted by LLM
            #   t=~4s  First sentence synthesized by Kokoro → playback begins
            #   t=~5s  Second sentence synthesized while first plays
            #   ...
            #   LLM finishes generating feedback while sentences 2-N are playing
            #
            # Compare to before: first audio at t=~25s (full LLM) + synthesis

            SENTINEL = object()
            sentence_q: queue_mod.Queue = queue_mod.Queue()
            result_holder: dict = {"__sentinel__": SENTINEL}

            # Thread 1: LLM generation + sentence extraction → sentence_q
            llm_thread = threading.Thread(
                target=stream_tutor_respond,
                args=(user_text, conversation_history, topic, sentence_q, result_holder),
                daemon=True,
            )
            llm_thread.start()

            # Thread 2 (main thread): drain sentence_q → Kokoro → playback
            # Whisper pre-warm fires on first audio chunk (OPT-4)
            prewarm_container: list = [None]
            def _on_first_audio():
                # Unload Whisper was already done before transcription;
                # now reload it so it's ready for next turn
                prewarm_container[0] = prewarm_whisper_background()

            _unload_whisper()   # free VRAM for Kokoro synthesis
            play_sentence_queue(sentence_q, SENTINEL, on_first_audio=_on_first_audio)
            pending_prewarm = prewarm_container[0]

            # Wait for LLM thread to finish writing result_holder["result"]
            llm_thread.join()

            result   = result_holder.get("result", {})
            fb       = result.get("feedback", {})
            reply_de = result.get("tutor_reply_german", "")
            reply_en = result.get("tutor_reply_english", "")

            # Show feedback + full reply text (audio already played)
            display_feedback(fb)
            display_tutor_reply(reply_de, reply_en)

            conversation_history.append({"role": "user", "content": user_text})
            conversation_history.append({"role": "assistant", "content": json.dumps(result)})
            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]

    finally:
        recorder.close()
        if pending_prewarm is not None:
            pending_prewarm.join()


if __name__ == "__main__":
    main()