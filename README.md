<p align="center">
  <img src="src/assets/logo.png" alt="WingmanAI logo" width="600" />
</p>

# WingmanAI

A real-time AI assistant that provides contextual help during video calls, interviews, presentations, and meetings using screen capture and audio analysis.

## Features

- **Live AI Assistance**: Real-time help during your session
- **Screen & Audio Capture**: Analyzes what you see and hear for contextual responses
- **Multiple AI Platforms**: Bring your own keys, or run fully offline — pick whichever fits your setup (see below)
- **Multiple Profiles**: Interview, Sales Call, Business Meeting, Presentation, Negotiation
- **Transparent Overlay**: Always-on-top window that can be positioned anywhere
- **Click-through Mode**: Make window transparent to clicks when needed
- **Cross-platform**: Works on macOS, Windows, and Linux (kinda, dont use, just for testing rn)

## AI Platforms

WingmanAI doesn't lock you into a single provider. Pick whichever mode fits your budget, latency, and privacy needs from the main screen — you can switch anytime.

### 1. BYOK (Bring Your Own Keys) — default

- **Transcription**: Gemini Live connection. Requires a **Gemini API key** — get one free at [Google AI Studio](https://aistudio.google.com/apikey).
- **AI responses**: Optional **Groq API key** for faster/cheaper responses — get one at [Groq Console](https://console.groq.com/keys). If left empty, Gemini Live answers instead.
- Model IDs for both the Gemini Live connection and the Groq response model are configurable in Settings.

### 2. Groq (fast & cheap)

- Uses Groq for everything: Whisper-based speech-to-text (~4s chunks) plus chat/vision responses and screenshot analysis.
- Requires only a **Groq API key** — [get one here](https://console.groq.com/keys). No Gemini key needed.
- Configurable Groq chat model and Groq image model, plus a "disable thinking" toggle for faster, lower-latency answers.

### 3. AWS Bedrock

- Uses an OpenAI-compatible Bedrock endpoint for chat/vision responses. Requires a **Bedrock API key** and the exact **Model ID** from your Bedrock console (e.g. `zai.glm-5`) — works across providers hosted behind Bedrock (DeepSeek, Meta, Z.AI/GLM, OpenAI gpt-oss, etc.).
- Since Bedrock has no realtime speech API, transcription still runs through **Groq's hosted Whisper** — a Groq API key is required alongside your Bedrock credentials.

### 4. Local AI (fully offline)

- Runs `llama.cpp` and `whisper.cpp` directly on your machine — no API key, no internet connection, and nothing leaves your computer.
- **Language model**: choose a GGUF preset (Qwen 3.5, from 0.8B up to 35B-A3B) or point at a custom Hugging Face repo / local `.gguf` file.
- **Transcription**: choose a Whisper model size (Tiny/Base/Small English) — downloaded automatically on first use.
- Best for privacy-sensitive use or when you don't want to manage API keys at all.

## Setup

1. **Pick an AI platform** from the list above and get the API key(s) it needs (or skip this entirely for Local AI).
2. **Install Dependencies**: `npm install`
3. **Run the App**: `npm start`

## Usage

1. Choose your AI platform and enter the required key(s) in the main window.
2. Choose your profile and language in settings.
3. Click "Start Session" to begin.
4. Position the window using keyboard shortcuts.
5. The AI will provide real-time assistance based on your screen and what interview asks.

## Keyboard Shortcuts

- **Window Movement**: `Ctrl/Cmd + Arrow Keys` - Move window
- **Click-through**: `Ctrl/Cmd + M` - Toggle mouse events
- **Close/Back**: `Ctrl/Cmd + \` - Close window or go back
- **Send Message**: `Enter` - Send text to AI

## Audio Capture

- **macOS**: [SystemAudioDump](https://github.com/Mohammed-Yasin-Mulla/Sound) for system audio
- **Windows**: Loopback audio capture
- **Linux**: Microphone input

## Requirements

- Electron-compatible OS (macOS, Windows, Linux)
- An API key for your chosen AI platform (not required for Local AI mode)
- Screen recording permissions
- Microphone/audio permissions

## Author

Sarthak Mishra (sarthakmishra.contact@gmail.com)
