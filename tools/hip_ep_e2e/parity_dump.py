#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Teacher-forced logits of an OGA model, for parity.py. Runs in the package's
Python (OGA's wheel is cp314-only), started by parity.py through the sysroot
loader with CWD at <pkg>/lib.

The text is cut to each target length T:
  - prefill path: one append of all T tokens; saves argmax at every position and
    the full logits at SAMPLE evenly spaced positions;
  - decode path: a fresh generator appends T - D tokens, then the last D tokens
    one at a time; saves argmax and logits of every step.
Also saves the token ids, so both sides are known to have read the same input,
and the kernel library this process actually mapped.
"""
import argparse

import numpy as np
import onnxruntime_genai as og

SAMPLE = 64        # prefill positions whose full logits are compared, per text
DECODE_STEPS = 32  # one-token decode steps compared, per text


def _generator(model, n_tokens):
    p = og.GeneratorParams(model)
    p.set_search_options(max_length=n_tokens + 1, do_sample=False)
    return og.Generator(model, p)


def written_argmax(a):
    """Argmax over the vocab slots the model actually wrote. A model need not fill
    every slot -- Qwen3.8-Flash-Next leaves its ngram placeholders unwritten, and
    they read back as nan -- and np.argmax would then return the first nan's index.
    Both sides return the same meaningless slot, so top-1 reads a perfect 1.0000
    while nothing is actually compared."""
    return np.where(np.isfinite(a), a, -np.inf).argmax(-1)


def prefill_rows(n_rows, want):
    """Rows of the prefill logits to compare, as indices into what the model
    returned. An export that emits the whole sequence gives `want` rows and we
    take SAMPLE of them evenly. Some exports emit only the final position and so
    give one row; that row is still the output of the entire prefill, so it is
    compared on its own rather than failing the run."""
    if n_rows == want:
        return np.linspace(0, want - 1, SAMPLE).round().astype(np.int64)
    if n_rows == 1:
        return np.zeros(1, dtype=np.int64)
    raise SystemExit(f"model returned logits for {n_rows} of {want} positions")


def _logits(gen):
    lg = np.asarray(gen.get_output("logits"))
    return lg.reshape(-1, lg.shape[-1])


def _mapped(substr):
    with open("/proc/self/maps") as f:
        paths = {line.split()[-1] for line in f if substr in line}
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lens", required=True, help="comma-separated target lengths T")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = og.Model(a.model)
    tok = og.Tokenizer(model)
    with open(a.text) as f:
        all_ids = np.asarray(tok.encode(f.read()), dtype=np.int32)
    arrays = {}
    for i, T in enumerate(int(x) for x in a.lens.split(",")):
        D = DECODE_STEPS
        if len(all_ids) < T:
            raise SystemExit(f"{a.text} has {len(all_ids)} tokens, need {T}")
        ids = all_ids[:T]

        gen = _generator(model, T)
        gen.append_tokens(ids)
        lg = _logits(gen)
        pos = prefill_rows(lg.shape[0], T)
        arrays.update({f"ids_{i}": ids, f"argmax_{i}": written_argmax(lg).astype(np.int32),
                       f"pos_{i}": pos, f"logits_{i}": lg[pos].astype(np.float32)})
        del gen, lg

        gen = _generator(model, T)
        gen.append_tokens(ids[:T - D])
        steps = []
        for tkn in ids[T - D:]:
            gen.append_tokens(np.asarray([tkn], dtype=np.int32))
            steps.append(_logits(gen)[-1])
        dl = np.stack(steps)
        arrays.update({f"dargmax_{i}": written_argmax(dl).astype(np.int32),
                       f"dlogits_{i}": dl.astype(np.float32)})
        del gen
        print(f"[parity_dump] text {i}: {T} tokens, vocab {dl.shape[-1]}", flush=True)

    libs = _mapped("libcustom_kernels")
    arrays["kernel_lib"] = np.array(libs[0] if len(libs) == 1 else ";".join(libs))
    np.savez(a.out, **arrays)
    print(f"[parity_dump] kernel lib {arrays['kernel_lib']} -> {a.out}")


if __name__ == "__main__":
    main()
