"""tools/vision/vocab_gguf.py - a vocabulary-only GGUF for strata-vision (A-43 fork, 2026-12-11).

mtmd opens the text model only for its vocabulary and n_embd, so a model file llama.cpp cannot load (another
layout, e.g. a PR's) is replaced by its tokenizer under the "llama" architecture with the model's n_embd and no
tensors - the same as glm5next_ref.py's "vocab" for GLM-5.3, for any model.  --pre renames tokenizer.ggml.pre where
the file spells it differently from llama.cpp (peasantsmith's Inkling 2 Small: "inkling" -> llama.cpp's "inkling2").

    python vocab_gguf.py --gguf-py third_party/llama.cpp-b12977/gguf-py --gguf <model>-00001-of-0000N.gguf \
        --n-embd 4608 [--pre inkling2] --out <name>-vocab.gguf
"""
from __future__ import annotations

import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--n-embd", type=int, required=True)
    ap.add_argument("--pre", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf

    r = gguf.GGUFReader(a.gguf)
    name = r.fields.get("general.name")
    w = gguf.GGUFWriter(a.out, arch="llama")
    w.add_string("general.name", f"{name.contents() if name else 'model'} vocabulary (for strata-vision)")
    w.add_uint32("llama.context_length", 65536)
    w.add_uint32("llama.embedding_length", a.n_embd)
    w.add_uint32("llama.block_count", 1)
    w.add_uint32("llama.feed_forward_length", a.n_embd)
    w.add_uint32("llama.attention.head_count", 32)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    for k, f in r.fields.items():
        if not k.startswith("tokenizer."):
            continue
        t, v = f.types[0], f.contents()
        if k == "tokenizer.ggml.pre" and a.pre:
            print(f"tokenizer.ggml.pre {v!r} -> {a.pre!r}")
            v = a.pre
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(k, v)
        else:
            w.add_key_value(k, v, t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(a.out)


if __name__ == "__main__":
    main()
