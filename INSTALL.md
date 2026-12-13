# Install CleanMyMic

CleanMyMic requires an Apple Silicon Mac (M1 or newer) and macOS 15 or later. Intel Macs are not supported.

## Build from source

Install Xcode (Swift 6.2 or newer), open Xcode once to finish setup, then compile the app:

```sh
git clone https://github.com/thisisvaze/cleanmymic.git
cd cleanmymic
swift build -c release --package-path mac
```

This verifies the Swift app compiles without installing or launching it.

## Run a local build

Download the Studio model and the quiet word recovery archive from the matching release. For a smaller build without the beta feature, omit the second download and unzip step. The installer build requires both.

```sh
mkdir -p models
curl -L -o /tmp/CleanMyMicStudio.mlpackage.zip \
  https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMicStudio-0.3.0.mlpackage.zip
unzip -q /tmp/CleanMyMicStudio.mlpackage.zip -d models
curl -fL -o /tmp/CleanMyMicRecovery.zip \
  https://github.com/thisisvaze/cleanmymic/releases/download/v0.3.0/CleanMyMicRecovery-0.3.0.zip
unzip -q /tmp/CleanMyMicRecovery.zip -d models
./mac/bundle.sh
./mac/driver/build.sh
./mac/driver/install.sh
open mac/build/CleanMyMic.app
```

- `./mac/bundle.sh install` copies the signed app straight into `/Applications/CleanMyMic.app` and launches it.
- `./mac/driver/build.sh` fetches pinned [BlackHole](https://github.com/ExistentialAudio/BlackHole) source and compiles `CleanMyMic.driver`.
- `./mac/driver/install.sh` asks for an administrator password and briefly restarts Core Audio - finish active calls and recordings first.
- If you have an Apple Developer ID or Apple Development certificate locally, `bundle.sh` signs the app with it so microphone permissions carry over across rebuilds. Otherwise it signs ad-hoc.

## First use

1. Open **CleanMyMic** from Applications (it lives in the menu bar).
2. Choose your physical mic in the menu. Click **Use as Mac input** for apps set to System Default. If an app has its own mic selected, choose **CleanMyMic** there. Set the app’s noise suppression to Off or Low to avoid double processing.
3. Allow microphone access when macOS prompts, then try **Mic check** in the CleanMyMic menu with headphones on to compare **Original** and **Cleaned**.
4. **Ready** means no app is reading from CleanMyMic (your physical mic is released). **In use** means audio is flowing.

The top switch turns cleanup on or off. Off passes original audio through the same virtual mic. Keep the app running. If CleanMyMic is the Mac input, quitting returns the Mac to the previous input when available. If you change the input in Sound settings, CleanMyMic respects that choice.

With a laptop lid closed, **Automatic** skips the built-in mic even when Sound still lists it as the default. If you explicitly selected the built-in mic, open the lid or choose an external mic from the menu.

**Settings > Cleanup** includes **Keep quiet words audible (beta)**, which may also raise nearby voices. It compares a few seconds of speech in memory and discards the comparison when you end the call or turn cleanup off. **Prefer non-Bluetooth mics in Automatic** only affects the source inside CleanMyMic. You can still select any connected mic directly. **Show Log in Finder** under About opens the local diagnostics log, which contains device and app details but no audio.

## Build a `.pkg` installer

With `models/CleanMyMicStudio.mlpackage` and `models/Recovery` in place:

```sh
# Unsigned local test package
./mac/installer/build.sh --unsigned

# Signed and notarized distribution package
APPLICATION_IDENTITY='Developer ID Application: Your Name (TEAM_ID)' \
INSTALLER_IDENTITY='Developer ID Installer: Your Name (TEAM_ID)' \
NOTARY_PROFILE=CleanMyMic ./mac/installer/build.sh
```

Outputs go to `mac/build/release/`.

## Remove CleanMyMic

Quit CleanMyMic, then remove the virtual audio driver:

```sh
./mac/driver/install.sh remove
```

(If installed from a `.pkg`, run `sudo "/Library/Application Support/CleanMyMic/uninstall.sh"` and restart.) Delete `CleanMyMic.app` from `/Applications`, remove any remaining Login Item in System Settings, and switch your call apps back to a physical microphone.
