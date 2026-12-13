# Səs Kit models

Speech-recognition models in [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (`ggml`) format, prepared for **Səs Kit** — an offline, on-device speech-recognition core for Android.

This repository holds **no code to build**. The model files are attached to [Releases](https://github.com/jshahriyarbadalov/ses-kit-models/releases), each with a pinned SHA-256. The app downloads them at runtime and checks the checksum before use.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Format: ggml](https://img.shields.io/badge/format-ggml%20(whisper.cpp)-informational)
![Language: az](https://img.shields.io/badge/language-Azərbaycanca-success)

## Models

| Model | Language | Based on | Size | Release |
|---|---|---|---|---|
| `ggml-small-az-q8_0.bin` | Azerbaijani | [LocalDoc/azerbaijani-whisper-small](https://huggingface.co/LocalDoc/azerbaijani-whisper-small) (whisper-small fine-tuned for Azerbaijani) | 252 MB | [`small-az-v1`](https://github.com/jshahriyarbadalov/ses-kit-models/releases/tag/small-az-v1) |

### `ggml-small-az-q8_0.bin`

| | |
|---|---|
| Architecture | Whisper small: 12 + 12 layers, d_model 768, 80 mel bins, 51 865 tokens |
| Quantization | `q8_0` (8-bit weights) |
| Size | 264 464 624 bytes |
| SHA-256 | `5b28f13908987821df30965b529b23e2701b4222a69c483ca88a2d558481ea46` |
| Source revision | `LocalDoc/azerbaijani-whisper-small` @ `88c9efdafe6e60e71be0c8c66840db676a255fe8` |
| Source file SHA-256 | `model.safetensors` — `86eff226a7a67e002de78ba8f0076b755cbae4072309f8bde5a058d68a047bb2` |
| Converted with | whisper.cpp `v1.9.6` |

#### Quality check

15 clips (175 s) from the test split of FLEURS Azerbaijani ([LocalDoc/fleurs-azerbaijani-asr](https://huggingface.co/datasets/LocalDoc/fleurs-azerbaijani-asr), CC-BY-4.0; every 31st clip of the first test shard), `whisper-cli -l az`, case and punctuation ignored:

| Model | WER | CER |
|---|---|---|
| `ggml-small-q8_0.bin` (original OpenAI whisper-small) | 47.0 % | 11.9 % |
| **`ggml-small-az-q8_0.bin`** | **15.5 %** | **3.6 %** |

This is a small sample. The source model's author reports **20.54 % WER / 5.72 % CER** on the full FLEURS Azerbaijani test set. English still works (`samples/jfk.wav` from whisper.cpp is transcribed correctly); other languages were not checked.

## Usage

Download and verify:

```bash
curl -L -O https://github.com/jshahriyarbadalov/ses-kit-models/releases/download/small-az-v1/ggml-small-az-q8_0.bin
curl -L -O https://github.com/jshahriyarbadalov/ses-kit-models/releases/download/small-az-v1/SHA256SUMS
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
```

Transcribe with whisper.cpp (16 kHz mono WAV):

```bash
whisper-cli -m ggml-small-az-q8_0.bin -l az -f speech.wav
```

Any whisper.cpp-based runtime that loads standard `ggml` Whisper models can use it. Set the language to `az` explicitly: auto-detection is less reliable on a fine-tuned model.

## How the file was made

1. Downloaded `model.safetensors`, `config.json` and `tokenizer.json` of the source revision above, and checked the SHA-256.
2. Converted to `ggml` f16 with [`tools/convert_hf_to_ggml_np.py`](tools/convert_hf_to_ggml_np.py). It follows the same logic as whisper.cpp's `models/convert-h5-to-ggml.py`, but reads the weights with `safetensors` + NumPy instead of PyTorch. The mel filters come from `whisper/assets/mel_filters.npz` of [openai/whisper](https://github.com/openai/whisper).
3. Quantized with whisper.cpp: `whisper-quantize ggml-small-az-f16.bin ggml-small-az-q8_0.bin q8_0`.

To reproduce:

```bash
pip install safetensors numpy
git clone --depth 1 https://github.com/openai/whisper
python3 tools/convert_hf_to_ggml_np.py <source-model-dir> whisper ggml-small-az-f16.bin
whisper-quantize ggml-small-az-f16.bin ggml-small-az-q8_0.bin q8_0
```

## License and attribution

- **Model files:** [Apache License 2.0](LICENSE), the license of the source model. They are a format conversion and quantization of **LocalDoc/azerbaijani-whisper-small**, which is itself a fine-tune of **OpenAI Whisper** (MIT). See [NOTICE](NOTICE).
- **`tools/convert_hf_to_ggml_np.py`:** adapted from whisper.cpp (MIT, © The ggml authors); its own header carries the notice.
- The FLEURS evaluation data is **not** redistributed here.

This project is not affiliated with LocalDoc, OpenAI or the ggml authors. All credit for the Azerbaijani fine-tune goes to LocalDoc.
