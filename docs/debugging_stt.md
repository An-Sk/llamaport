# Debugging local STT (llama.cpp + Qwen3-ASR + Hermes)

A practical, ordered runbook for "the microphone button in Hermes doesn't
produce text". It separates the four places a failure can hide:

```
[1] Hermes config / provider selection
    ↓
[2] llama-server (model) on :8901
    ↓
[3] hermes_stt.py bridge (audio format + response shape)
    ↓
[4] Browser / OS microphone capture
```

Work top to bottom. Most "the ASR model is broken" reports turn out to be
step 4: Chrome/Edge recording a different (silent) input device.

---

## 0. The stack this applies to

| Piece | What it is |
|---|---|
| `llama-server.exe` (llama.cpp b12977, Vulkan) | loads `Qwen3-ASR-0.6B-Q8_0.gguf` + `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` on the RX 580, listens on `127.0.0.1:8901` |
| `launch_stt.py` (this repo) | standalone launcher for that server; `-c 8192 -np 1 -t 4 -ngl 99 --device Vulkan0 --api-key <KEY>`; `--detach` runs it hidden and prints the PID |
| `hermes_stt.py` (kept next to the model files in `../stt-spike/`) | stdlib-only command provider bridge: converts any audio to 16 kHz mono WAV, POSTs `/v1/audio/transcriptions`, extracts `.text`, writes `{output_path}` |
| Hermes `stt.providers.qwen3asr: type: command` | invokes the bridge on each voice note; **not** faster-whisper, **not** the `openai` provider |

Why the bridge exists: b12977 returns
`{"type":"transcript.text.done","text":…}` instead of OpenAI's `{"text":…}`,
and only decodes **WAV** (WebM/Opus and M4A return HTTP 400). Hermes's webapp
records WebM/Opus, so the bridge converts with ffmpeg first.

---

## 1. Check the provider wiring

In `%LOCALAPPDATA%\hermes\config.yaml` (or the active profile's
`config.yaml` under `%LOCALAPPDATA%\hermes\profiles\<name>\`):

```yaml
stt:
  enabled: true
  provider: "qwen3asr"
  language: "en"
  providers:
    qwen3asr:
      type: "command"
      command: '"<PYTHON_EXE>" "<PATH_TO_HERMES_STT_PY>" "{input_path}" "{output_path}" {language}'
      format: "txt"
      language: "en"
      timeout: 600
```

Checks:
- **Multiple agents/profiles?** Each profile has its own `config.yaml`. A
  profile still on `stt.provider: local` will try faster-whisper and show
  `Local Whisper couldn't be set up: ['stt-whisper']` — that message is
  unrelated to the command provider.
- **No restart needed.** `speech.transcription.transcriber._load_stt_config()`
  calls `load_config()` on every transcription and the config cache is keyed by
  file signature (mtime/size). **Refresh the browser tab** so the web settings
  dropdown reloads custom provider names.
- **Proof it was used:** `%LOCALAPPDATA%\hermes\logs\agent.log` should show
  `Transcribing hermes-desktop-voice-*.webm via command STT provider 'qwen3asr'...`.
- Do **not** set `normalize: true` on the provider: Hermes would produce M4A,
  which llama.cpp b12977 rejects. The bridge does its own conversion to WAV.

---

## 2. Check the model server

```powershell
python "D:\llms\models\testing\model_manager\launch_stt.py"
# or hidden in the background (prints PID + log path):
python "D:\llms\models\testing\model_manager\launch_stt.py" --detach
```

The script is idempotent: if `/health` already answers it prints that and
exits. Confirm:

```powershell
curl.exe -s http://127.0.0.1:8901/health
# {"status":"ok"}
```

Fast smoke test with any 16 kHz WAV (the bridge extracts the text field):

```powershell
python "<PATH_TO_HERMES_STT_PY>" "<INPUT.wav>" "<OUT.txt>" en
Get-Content "<OUT.txt>"
```

`--detach` logs llama-server output to `model_manager\logs\stt-server.log`.
Every bridge call is logged to `model_manager\logs\stt-bridge.log` with
`REQUEST` (file, size, converted duration, language) and `RESPONSE`
(chars, tokens, short text excerpt). That log is the first place to look.

---

## 3. Check the microphone with ffmpeg (isolates OS/mic from browser)

ffmpeg is not on PATH on the Windows host; Hermes bundles it at:

```
%LOCALAPPDATA%\hermes\tools\ffmpeg-9.0.1-win32-x64\bin\ffmpeg.exe
```

### 3.1 List audio inputs

```powershell
$ff = "$env:LOCALAPPDATA\hermes\tools\ffmpeg-9.0.1-win32-x64\bin\ffmpeg.exe"
& $ff -list_devices true -f dshow -i dummy
```

`Error opening input file dummy.` at the end is normal — `-list_devices` only
prints the list. Note the `(audio)` entries and their **Alternative name**
strings. Cyrillic device names get mangled by PowerShell 5.1 `.ps1` files, so
prefer the ASCII `@device_cm_{...}` alternative name in scripts.

### 3.2 Record yourself

```powershell
$dev = 'audio=@device_cm_{...}\wave_{...}'   # from step 3.1
& $ff -f dshow -i $dev -t 10 -ar 16000 -ac 1 "D:\llms\models\testing\stt-spike\my-mic.wav"
start "" "D:\llms\models\testing\stt-spike\my-mic.wav"   # listen to self
```

`-ar 16000 -ac 1` produces exactly the WAV format llama.cpp expects
(32 KB/s → 1.92 MB/minute).

### 3.3 Check signal level

```powershell
& $ff -i "D:\llms\models\testing\stt-spike\my-mic.wav" -af volumedetect -f null NUL
```

Healthy speech is typically `mean_volume: -30..-20 dB`, `max_volume` above
`-10 dB`. `-inf dB` / near-silence means Windows device, mute, or hardware.

### 3.4 Run ASR on your own recording

```powershell
python "<PATH_TO_HERMES_STT_PY>" "D:\llms\models\testing\stt-spike\my-mic.wav" "<OUT.txt>" en
Get-Content "<OUT.txt>"
```

- **Your WAV transcribes correctly** → mic, model, and bridge are fine. Go to
  step 4 (browser).
- **WAV is silent** → fix Windows input device / mute / hardware.
- **WAV has voice but ASR returns empty** → check `stt-bridge.log` for the
  duration and token counts; verify the WAV is 16 kHz mono PCM and the server
  is on the matching port/API key.

---

## 4. Check the browser microphone (the usual culprit)

In Edge/Chrome → site settings for the Hermes webapp → **Microphone**:
select the real hardware input explicitly (e.g. the webcam mic), not a
virtual/silent device such as `Virtual Mic (Virtual Mic for AudioRelay)`.
Also verify Windows → Settings → System → Sound → Input, and that the site is
not muted/blocked.

Quick sanity check using `stt-bridge.log` after a webapp voice note:

| Browser WebM bitrate (bytes / converted seconds) | Meaning |
|---|---|
| ~8 KB/s or more | real speech (Opus) |
| ~250 B/s | Opus silence/DTX frames — browser is recording a silent/muted input |

Silence produces `out_tokens=4` and `text=''`. The bridge now exits with code
3 and an actionable stderr message in that case, so Hermes shows
`Local STT returned an empty transcript for ... (X.XX s of audio, 4 out tokens)`
instead of the confusing `wrote no output file ... and produced no stdout`.

---

## 5. Duration, pauses, and temporary files

Measured with `-c 8192 -np 1` on Qwen3-ASR-0.6B:

- Audio is tokenized at a fixed **~13 tokens/second — silence is not free**
  (60 s pure silence = 790 tokens).
- Total input + output tokens must fit in 8,192 → hard ceiling ≈ **10 min**,
  safe practical limit **~8 min**; 3 min uses ~2,600 tokens (~32%).
  A 600 s dense clip hits the ceiling and truncates mid-sentence.
- **What cuts a dictation short in practice:** Hermes's UI hard cap
  `voice.max_recording_seconds` defaults to **120 s** (2 min) — the composer
  auto-stops and transcribes at the deadline (`use-voice-recorder.ts`). To
  blabber longer in one press, set `voice.max_recording_seconds: 480` in
  `config.yaml` (or **Voice settings → Max Recording Length**); `0` removes
  the cap entirely, but then the model's 8,192-token ceiling truncates around
  10 min instead.
- Other Hermes caps: command provider `timeout: 600`, webapp upload 25 MB,
  default command upload `MAX_FILE_SIZE = 25 MB` (16 kHz mono WAV ≈ 1.92
  MB/min). Oversized remote inputs are split at silences.

Where recordings go (all verified in the installed `hermes-agent` source):

| Artifact | Location | Deleted after |
|---|---|---|
| Webapp mic upload | `%LOCALAPPDATA%\Temp\hermes-desktop-voice-*` | **Immediately** in `finally` (seconds) |
| Command provider workdir | `%LOCALAPPDATA%\Temp\hermes-cmd-stt-<provider>-*` | On `TemporaryDirectory` exit (seconds) |
| Bridge's converted WAV | `%LOCALAPPDATA%\Temp\hermes-local-stt-*` | On `TemporaryDirectory` exit (seconds) |
| Platform voice notes / TTS cache | `%LOCALAPPDATA%\hermes\audio_cache` | Hourly housekeeping, max age **24 h** |
| Bridge diagnostics | `model_manager\logs\stt-bridge.log` | Persistent (manual cleanup) |

---

## 6. Quick checklist

1. `curl http://127.0.0.1:8901/health` → `{"status":"ok"}`; else run `launch_stt.py`.
2. `agent.log` → `via command STT provider 'qwen3asr'`; else fix config/profile and refresh browser.
3. ffmpeg dshow record → listen → `volumedetect` → `hermes_stt.py` → correct text.
4. Edge/Chrome site microphone = real webcam mic, not a virtual mic.
5. `stt-bridge.log` → `REQUEST`/`RESPONSE` for the exact failure.
6. Recording stops after ~2 min? Raise `voice.max_recording_seconds` (default 120; 480 ≈ 8 min safe).
7. Mobile voice message arrives as a raw `.m4a` attachment with "could not be
   transcribed automatically"? The mobile "send voice message" path uploads a
   chat attachment and can bypass auto-STT entirely — check `agent.log` for
   `Transcribing user voice:` and `stt-bridge.log` for a `REQUEST`. If neither
   exists, `stt.provider` was never called (it is configured on the **server**,
   not the phone); the gateway's `_classify_inbound_media` only auto-transcribes
   `MessageType.VOICE` / `audio/*` clips, not `AUDIO`/`DOCUMENT` attachments.
   The file still lands in `%LOCALAPPDATA%\hermes\attachments\voice-message-*.m4a`
   and can be transcribed manually with the bridge command in step 3.4.
