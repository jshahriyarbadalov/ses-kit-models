# SPDX-License-Identifier: MIT
#
# Adapted from models/convert-h5-to-ggml.py of whisper.cpp
# (https://github.com/ggml-org/whisper.cpp).
#
# MIT License
#
# Copyright (c) 2023-2026 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Convert a Hugging Face Whisper checkpoint (model.safetensors + config.json +
tokenizer.json) to whisper.cpp ggml format WITHOUT PyTorch.

Same output format and tensor handling as whisper.cpp v1.9.6
models/convert-h5-to-ggml.py (f16 for 2-D weights, f32 for 1-D tensors,
conv biases and positional embeddings, proj_out skipped), but weights are read
with safetensors+numpy and the vocab comes from tokenizer.json (model.vocab),
which is the same byte-level BPE table as vocab.json.

Usage: convert_hf_to_ggml_np.py <dir_model> <path to openai/whisper repo> <out.bin>
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

CONV_MAP = {
    'self_attn.k_proj': 'attn.key',
    'self_attn.q_proj': 'attn.query',
    'self_attn.v_proj': 'attn.value',
    'self_attn.out_proj': 'attn.out',
    'self_attn_layer_norm': 'attn_ln',
    'encoder_attn.q_proj': 'cross_attn.query',
    'encoder_attn.v_proj': 'cross_attn.value',
    'encoder_attn.out_proj': 'cross_attn.out',
    'encoder_attn_layer_norm': 'cross_attn_ln',
    'fc1': 'mlp.0',
    'fc2': 'mlp.2',
    'final_layer_norm': 'mlp_ln',
    'encoder.layer_norm.bias': 'encoder.ln_post.bias',
    'encoder.layer_norm.weight': 'encoder.ln_post.weight',
    'encoder.embed_positions.weight': 'encoder.positional_embedding',
    'decoder.layer_norm.bias': 'decoder.ln.bias',
    'decoder.layer_norm.weight': 'decoder.ln.weight',
    'decoder.embed_positions.weight': 'decoder.positional_embedding',
    'decoder.embed_tokens.weight': 'decoder.token_embedding.weight',
    'proj_out.weight': 'decoder.proj.weight',
}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def map_name(src: str) -> str:
    nn = src.split(".")[1:]  # drop leading "model."
    if nn[1] == "layers":
        nn[1] = "blocks"
        if ".".join(nn[3:-1]) == "encoder_attn.k_proj":
            mapped = "attn.key" if nn[0] == "encoder" else "cross_attn.key"
        else:
            mapped = CONV_MAP[".".join(nn[3:-1])]
        return ".".join(nn[:3] + [mapped] + nn[-1:])
    name = ".".join(nn)
    return CONV_MAP.get(name, name)


def main():
    dir_model, dir_whisper, fname_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hp = json.load(open(dir_model / "config.json", encoding="utf8"))
    max_length = hp.get("max_length") or hp.get("max_target_positions", 448)
    n_mels = hp["num_mel_bins"]
    with np.load(dir_whisper / "whisper" / "assets" / "mel_filters.npz") as f:
        filters = f[f"mel_{n_mels}"]
    tokens = json.load(open(dir_model / "tokenizer.json", encoding="utf8"))["model"]["vocab"]

    with open(fname_out, "wb") as fout:
        fout.write(struct.pack("i", 0x67676d6c))
        for v in (hp["vocab_size"], hp["max_source_positions"], hp["d_model"], hp["encoder_attention_heads"],
                  hp["encoder_layers"], max_length, hp["d_model"], hp["decoder_attention_heads"],
                  hp["decoder_layers"], n_mels, 1):  # last = use_f16
            fout.write(struct.pack("i", int(v)))

        fout.write(struct.pack("i", filters.shape[0]))
        fout.write(struct.pack("i", filters.shape[1]))
        fout.write(filters.astype(np.float32).tobytes())

        byte_decoder = {v: k for k, v in bytes_to_unicode().items()}
        fout.write(struct.pack("i", len(tokens)))
        for tok, _ in sorted(tokens.items(), key=lambda x: x[1]):
            text = bytearray([byte_decoder[c] for c in tok])
            fout.write(struct.pack("i", len(text)))
            fout.write(text)

        n = 0
        with safe_open(dir_model / "model.safetensors", "np") as st:
            for src in st.keys():
                if src.endswith("proj_out.weight"):
                    continue
                name = map_name(src)
                data = st.get_tensor(src).squeeze().astype(np.float16)
                if name in ("encoder.conv1.bias", "encoder.conv2.bias"):
                    data = data.reshape(data.shape[0], 1)
                n_dims = len(data.shape)
                ftype = 1
                if n_dims < 2 or name in ("encoder.conv1.bias", "encoder.conv2.bias",
                                          "encoder.positional_embedding", "decoder.positional_embedding"):
                    data = data.astype(np.float32)
                    ftype = 0
                name_b = name.encode("utf-8")
                fout.write(struct.pack("iii", n_dims, len(name_b), ftype))
                for i in range(n_dims):
                    fout.write(struct.pack("i", data.shape[n_dims - 1 - i]))
                fout.write(name_b)
                fout.write(np.ascontiguousarray(data).tobytes())
                n += 1
    print(f"Done: {fname_out} ({n} tensors, {len(tokens)} tokens)")


if __name__ == "__main__":
    main()
