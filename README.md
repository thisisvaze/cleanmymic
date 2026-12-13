# CleanMyMic

A small macOS menu bar app that removes background noise, room echo and nearby voices from your microphone in Zoom, Meet, Teams, OBS and any other app. Everything runs locally on Apple Silicon - free, open source, no account, no cloud.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/menu-dark.png">
    <img src="docs/images/menu-light.png" width="440" alt="CleanMyMic menu bar panel showing cleanup active on AirPods Pro and Mic check toggled to Cleaned">
  </picture>
</p>

**[Download CleanMyMic 0.3.0 (.pkg)](https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMic-0.3.0-arm64.pkg)** · Apple Silicon (M1+), macOS 15+ · **[Hear blind A/B samples in your browser](https://thisisvaze.github.io/cleanmymic/#hear)**

Pick your physical mic in the menu and click **Use as Mac input** once for apps set to System Default. For just one app, select **CleanMyMic** in that app instead. The top switch changes what people hear: cleaned audio when on, original audio when off. Both use the same virtual mic.

## How it compares on Mac

| Tool | Price | Offline / no account | Works in every app | Nearby voices | Studio polish | Platform |
|---|---|---|---|---|---|---|
| **CleanMyMic** | Free (open source) | Yes | Yes (virtual mic) | Yes | Built-in (0 ms) | macOS Apple Silicon |
| Apple Voice Isolation | Free (built-in) | Yes | Per-app support | Partial | No | macOS |
| Krisp | $8-12/mo | Account required | Yes | Yes | Paid tiers | macOS / Windows |
| DeepFilterNet3 | Free (open source) | Yes | CLI / plugin | Limited | No | Cross-platform |
| NVIDIA Broadcast | Free (RTX GPU) | Yes | Yes | Yes | Yes | Windows only |

### Voice isolation benchmark

Scored across all 120 real calls (40 per set) from Krisp's public [Voice Isolation Benchmark](https://huggingface.co/datasets/Krisp-AI/VoiceIsolation-Benchmark-Dataset) using Whisper large-v3-turbo (mean per-clip WER capped at 100%; lower WER and higher background-voice suppression are better):

| Set (40 real calls each) | Raw mic | CleanMyMic Studio | Krisp VI 2.5 HD | DeepFilterNet3 |
|---|---:|---:|---:|---:|
| Work calls - Word Error Rate | 26.1% | 12.0% | **10.3%** | 20.6% |
| Call center - Word Error Rate | 20.3% | **13.2%** | 14.8% | 19.8% |
| Phone calls - Word Error Rate | **3.7%** | 4.1% | 4.3% | 6.3% |
| Work calls - Background voice removed | - | **38.4 dB** | 30.9 dB | 14.8 dB |
| Call center - Background voice removed | - | **41.4 dB** | 29.4 dB | 18.6 dB |

Krisp VI 2.5 HD is Krisp's published benchmark output (not the current Krisp Mac app) and DeepFilterNet3 is stock 0.5.6. On already-filtered phone calls no processor beat raw input. CleanMyMic is scored on its default app pipeline (float output; published Krisp and DFN3 files are 16-bit PCM).

**[Listen to side-by-side room comparisons in your browser](https://thisisvaze.github.io/cleanmymic/#hear)** (time-aligned, loudness-matched, with a blind mode toggle).

## How light it is

Processing and memory figures below were measured on an M5 Pro (macOS 27.2) with the 0.2.3 Studio pipeline. Optional quiet word recovery uses additional memory and CPU.

| | |
|---|---|
| Idle in menu bar | **30 MB** memory · **0.0% CPU** (physical mic released, model kept warm so the first word isn't clipped) |
| Active processing | **0.60 ms** per 10 ms frame (default pipeline, RTF 0.060; 0.69 ms with opt-in Studio Polish; +0.45 ms with opt-in speaker AEC) |
| Peak memory in a call | **66 MB** memory footprint |
| Algorithmic latency | **40 ms** (20 ms window + 20 ms lookahead; 0 ms extra for Studio Polish & speaker AEC) |
| Size | **78 MB** app including both models and the speaker comparison runtime |
| Network | **None** (no network calls, telemetry or update checker) |
| Code | Native Swift app, no Electron or third-party Swift packages |

## What it does

- **Cleanup** - removes fans, typing, room echo, street noise and nearby speakers in real time using an on-device Core ML model, with a transparent preamp for quiet microphones and clock-drift resampling between physical and virtual devices
- **Studio polish** - optional 0 ms broadcast chain after cleanup: 80 Hz high-pass filter, mouth de-click, dynamic de-plosive, adaptive EQ, 2.8 kHz harshness taming, 6.5 kHz split-band de-esser, speech-gated leveler, fast vocal compressor and an always-on -1 dBTP peak limiter
- **Keep quiet words audible** (beta, off by default) - uses the last few seconds of speech to help when your voice fades mid-sentence. It can also bring up nearby voices. The comparison runs on this Mac, with no enrollment or saved voice profile
- **Prefer non-Bluetooth mics in Automatic** - helps keep headphones in stereo by choosing a wired or built-in mic inside CleanMyMic. The app respects your choice in Sound settings. A new headset won't interrupt an open stream while its current mic is connected
- **Speaker echo cancellation** (opt-in) - removes audio playing from your Mac or display speakers before neural cleanup using macOS Core Audio Process Taps (no second virtual driver) and a 200 ms two-path adaptive filter
- **Stays out of the way** - shows **Ready** when idle and only opens your mic while a call or recording app is actually using CleanMyMic (**In use**). Turning the top switch off passes original audio straight through without disconnecting your mic
- **Mic check** - hear **Original** vs **Cleaned** in your headphones before joining a call

## Install

Run the [installer](https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMic-0.3.0-arm64.pkg), restart your Mac so the virtual mic loads, then open **CleanMyMic** from Applications. Keep it running even when cleanup is off so the virtual mic can pass audio through.

Turn your call app's built-in noise suppression off or to Low so it doesn't double-process your voice.

### Build it yourself

Needs an Apple Silicon Mac (macOS 15+) and Xcode (Swift 6.2+). Model weights (`.mlpackage`) stay outside git and are attached to each GitHub Release so you can build and run directly from source:

```sh
git clone https://github.com/thisisvaze/cleanmymic.git
cd cleanmymic
mkdir -p models
curl -L -o /tmp/CleanMyMicStudio.mlpackage.zip \
  https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMicStudio-0.3.0.mlpackage.zip
unzip -q /tmp/CleanMyMicStudio.mlpackage.zip -d models
curl -fL -o /tmp/CleanMyMicRecovery.zip \
  https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMicRecovery-0.3.0.zip
unzip -q /tmp/CleanMyMicRecovery.zip -d models
./mac/bundle.sh install
./mac/driver/build.sh
./mac/driver/install.sh
```

`./mac/bundle.sh` on its own builds and signs `mac/build/CleanMyMic.app` (using your Developer ID or Apple Development certificate so mic permission sticks across rebuilds, or ad-hoc if none). See [INSTALL.md](INSTALL.md) for `.pkg` signing, notarization and uninstall steps.

### Exporting a model to Core ML

`model/` has the streaming PyTorch architectures and Core ML exporter (`model/export.py`). You only need Python 3.12+ and [uv](https://docs.astral.sh/uv/) if exporting your own `.pt` or DeepFilterNet3 `.ckpt.best` checkpoint:

```sh
uv sync --locked
uv run --locked model/export.py path/to/checkpoint.pt models/CleanMyMicStudio.mlpackage
# Or fuse a stock DeepFilterNet3 clean branch with a nearby-voice guide checkpoint:
uv run --locked model/export.py path/to/model_120.ckpt.best models/CleanMyMicStudio.mlpackage --fuse path/to/guide.pt
```

## Tests

```sh
swift test --package-path mac
uv run --locked model/dfn3_studio.py
uv run --locked model/dfn3_fused.py
python3 mac/installer/verify.py
./mac/live.sh models/CleanMyMicStudio.mlpackage --check-bypass
```

With the app installed and running, `swift mac/micgap.swift` times how long the virtual microphone stays silent after an app opens it.

## License

Original code, `CleanMyMicStudio.mlpackage` and `QuietWords.bin` are [MIT licensed](LICENSE). The driver builds from [BlackHole](https://github.com/ExistentialAudio/BlackHole) (GPL-3.0). For DeepFilterNet, CAM++, sherpa-onnx, ONNX Runtime and other components see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
