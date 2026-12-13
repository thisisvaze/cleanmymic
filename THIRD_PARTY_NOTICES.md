# Third-party notices

Original CleanMyMic code and documentation use the root [MIT license](LICENSE). Third-party components and sample audio retain their original licenses below.

## DeepFilterNet

[`model/dfn3.py`](model/dfn3.py) adapts layers, features, and framing from [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), copyright (c) 2021 Hendrik Schröter. DeepFilterNet offers MIT or Apache-2.0 licensing; this repository includes its [MIT notice](licenses/DeepFilterNet-MIT.txt).

## BlackHole virtual audio driver

[`mac/driver/build.sh`](mac/driver/build.sh) fetches [BlackHole](https://github.com/ExistentialAudio/BlackHole) at commit `574029f0d3175ccf29a826d74be4da3967b1cb92`, copyright © 2019-2026 Existential Audio Inc. The fetched driver source uses GPL-3.0; its [upstream license and notices](licenses/BlackHole.txt) are kept separately from the app's MIT license.

## Sample audio (`docs/audio/`)

- `open_office-*.m4a` (`work/175.wav`) and `call_center-*.m4a` (`call_center/030.wav`) are excerpts from the [Krisp-AI Voice Isolation Benchmark Dataset](https://huggingface.co/datasets/Krisp-AI/VoiceIsolation-Benchmark-Dataset), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes: excerpting, delay alignment, active-speech loudness matching, AAC encoding, and labeled model processing. The original creators do not endorse CleanMyMic.
- `keyboard-*.m4a` mixes narration from [LibriSpeech 5703-47212-0000](https://librosa.org/data/audio/5703-47212-0000.hq.ogg) (*The Ashiel Mystery*, narrated by Garth Comira; LibriSpeech by Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) with [typing on laptop keyboard 1.wav](https://freesound.org/people/Sorinious_Genious/sounds/561102/) by Sorinious_Genious ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)). Changes: excerpting, resampling, mixing, delay alignment, active-speech loudness matching, AAC encoding, and labeled model processing.

## Models and dependencies

Pre-trained Core ML model weights (`CleanMyMicStudio.mlpackage`) are kept outside git, bundled in the signed installer, and attached to GitHub Releases so users can build from source. The released weights are MIT licensed (same as the root [LICENSE](LICENSE)); training scripts and datasets are not published. Python export dependencies are listed in [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) and retain their own licenses.

## Quiet word recovery

The optional controller weights (`QuietWords.bin`) use the root MIT license. Training used resampled, mixed and level-adjusted clips from [CSTR VCTK 0.92](https://doi.org/10.7488/ds/2645) by Junichi Yamagishi, Christophe Veaux and Kirsten MacDonald and [LibriSpeech](https://www.openslr.org/12/) by Panayotov et al. (both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with CC0 sounds from Freesound by Q.K. (56236), oen (263555) and Sorinious_Genious (561102). No training audio is included.

- [IIC / 3D-Speaker CAM++](https://www.modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k/summary) ([Wang et al.](https://arxiv.org/abs/2303.00332)), Apache-2.0. The [sherpa-onnx conversion](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx) is renamed `CAM++.onnx` and otherwise unchanged.
- [sherpa-onnx 2.0.4](https://github.com/k2-fsa/sherpa-onnx/tree/v2.0.4) (Apache-2.0) and [ONNX Runtime 1.28.2](https://github.com/microsoft/onnxruntime/tree/v1.28.2) (MIT). The C header and two runtime libraries come from the [arm64 core wheel](https://pypi.org/project/sherpa-onnx-core/2.0.4/). The libraries are re-signed for the app.
- Full license texts and dependency notices accompany these files in `Notices` inside the release archive and the app’s Resources. See `Notices/SOURCES.txt` for upstream versions. The source for Eigen (MPL-2.0) is [available here](https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz).
