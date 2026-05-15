#!/usr/bin/env python3
"""Side-by-side sampling from the Powell-ablation models.

Reads a list of labeled prompts from a file, generates completions from both
models with the same seed, and emits a markdown comparison report.

Prompt file format:
    # optional label
    prompt text on one or more lines
    (blank line separates prompts)

Usage:
    python compare.py prompts.txt
    python compare.py prompts.txt --iter 1000 -o comparison_iter1000.md
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import tiktoken

sys.path.insert(0, str(Path(__file__).parent / "nanoGPT"))
from model import GPTConfig, GPT  # noqa: E402

DEFAULT_FULL_DIR = "nanoGPT/out-fomc-full"
DEFAULT_REDACTED_DIR = "nanoGPT/out-fomc-redacted"


def load_model(ckpt_path: str, device: str) -> tuple[GPT, int]:
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**checkpoint["model_args"])
    model = GPT(cfg)
    sd = checkpoint["model"]
    prefix = "_orig_mod."
    for k in list(sd.keys()):
        if k.startswith(prefix):
            sd[k[len(prefix) :]] = sd.pop(k)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, checkpoint.get("iter_num", -1)


def generate(
    model: GPT,
    enc,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: str,
) -> str:
    torch.manual_seed(seed)
    ids = enc.encode(prompt, allowed_special={"<|endoftext|>"})
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
    with torch.no_grad():
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    return enc.decode(y[0].tolist())


def parse_prompts(path: str) -> list[tuple[str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    items: list[tuple[str, str]] = []
    label: str | None = None
    buf: list[str] = []

    def flush():
        nonlocal label, buf
        if buf:
            items.append((label or "", "\n".join(buf)))
        label = None
        buf = []

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            label = line.lstrip("# ").strip()
        elif line.strip() == "":
            flush()
        else:
            buf.append(line)
    flush()
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", help="prompts file")
    ap.add_argument("--full-dir", default=DEFAULT_FULL_DIR)
    ap.add_argument("--redacted-dir", default=DEFAULT_REDACTED_DIR)
    ap.add_argument("--iter", type=int, help="use ckpt_iter{NNNNN}.pt from each out_dir")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="mps")
    ap.add_argument("-o", "--output", default="-", help="output file, '-' for stdout")
    args = ap.parse_args()

    ckpt_name = f"ckpt_iter{args.iter:05d}.pt" if args.iter is not None else "ckpt.pt"
    full_ckpt = os.path.join(args.full_dir, ckpt_name)
    redacted_ckpt = os.path.join(args.redacted_dir, ckpt_name)

    print(f"Loading Model A from {full_ckpt}", file=sys.stderr)
    model_a, iter_a = load_model(full_ckpt, args.device)
    print(f"Loading Model B from {redacted_ckpt}", file=sys.stderr)
    model_b, iter_b = load_model(redacted_ckpt, args.device)
    enc = tiktoken.get_encoding("gpt2")

    prompts = parse_prompts(args.prompts)
    print(f"Generating for {len(prompts)} prompts...", file=sys.stderr)

    out: list[str] = []
    out.append("# Powell-ablation comparison")
    out.append("")
    out.append(f"- **Model A** (full corpus): `{full_ckpt}` — iter {iter_a}")
    out.append(f"- **Model B** (Powell-redacted): `{redacted_ckpt}` — iter {iter_b}")
    out.append(
        f"- sampling: max_new_tokens={args.max_new_tokens}, "
        f"temperature={args.temperature}, top_k={args.top_k}, seed={args.seed}"
    )
    out.append("")

    for i, (label, prompt) in enumerate(prompts, 1):
        print(f"  [{i}/{len(prompts)}] {label or prompt[:40]!r}", file=sys.stderr)
        gen_a = generate(
            model_a, enc, prompt,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, seed=args.seed, device=args.device,
        )
        gen_b = generate(
            model_b, enc, prompt,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, seed=args.seed, device=args.device,
        )

        heading = f"## {i}. {label}" if label else f"## Prompt {i}"
        out.append(heading)
        out.append("")
        out.append("**Prompt** (verbatim):")
        out.append("")
        out.append("```")
        out.append(prompt)
        out.append("```")
        out.append("")
        out.append("**Model A (full):**")
        out.append("")
        out.append("```")
        out.append(gen_a)
        out.append("```")
        out.append("")
        out.append("**Model B (redacted):**")
        out.append("")
        out.append("```")
        out.append(gen_b)
        out.append("```")
        out.append("")

    text = "\n".join(out)
    if args.output == "-":
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
