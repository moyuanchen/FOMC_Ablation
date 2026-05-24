"""Side-by-side sampling from Model A (full) and Model B (redacted).

Reads a list of labeled prompts and emits a markdown comparison report:
identical seeds + sampling params, so any divergence is attributable to the
training-data difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import tiktoken

from ablate_lm.paths import (
    CKPT_FULL, CKPT_REDACTED, COMPARISON_MD, RESULTS_DIR, NANOGPT, CONFIGS,
)

if str(NANOGPT) not in sys.path:
    sys.path.insert(0, str(NANOGPT))
from model import GPTConfig, GPT  # noqa: E402


def load_model(ckpt_path, device: str):
    checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = GPTConfig(**checkpoint["model_args"])
    model = GPT(cfg)
    sd = checkpoint["model"]
    prefix = "_orig_mod."
    for k in list(sd.keys()):
        if k.startswith(prefix):
            sd[k[len(prefix):]] = sd.pop(k)
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, checkpoint.get("iter_num", -1)


def generate(model, enc, prompt, *, max_new_tokens, temperature, top_k, seed, device):
    torch.manual_seed(seed)
    ids = enc.encode(prompt, allowed_special={"<|endoftext|>"})
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
    with torch.no_grad():
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    return enc.decode(y[0].tolist())


def parse_prompts(path):
    text = Path(path).read_text(encoding="utf-8")
    items = []
    label = None
    buf = []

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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="?", default=str(CONFIGS / "prompts.txt"))
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("-o", "--output", default=str(COMPARISON_MD))
    args = ap.parse_args(argv)

    print(f"Loading Model A from {CKPT_FULL}", file=sys.stderr)
    model_a, iter_a = load_model(CKPT_FULL, args.device)
    print(f"Loading Model B from {CKPT_REDACTED}", file=sys.stderr)
    model_b, iter_b = load_model(CKPT_REDACTED, args.device)
    enc = tiktoken.get_encoding("gpt2")

    prompts = parse_prompts(args.prompts)
    print(f"Generating for {len(prompts)} prompts...", file=sys.stderr)

    out = []
    out.append("# Ablation comparison (Model A vs. Model B)")
    out.append("")
    out.append(f"- **Model A** (full corpus): `{CKPT_FULL}` — iter {iter_a}")
    out.append(f"- **Model B** (target redacted): `{CKPT_REDACTED}` — iter {iter_b}")
    out.append(
        f"- sampling: max_new_tokens={args.max_new_tokens}, "
        f"temperature={args.temperature}, top_k={args.top_k}, seed={args.seed}"
    )
    out.append("")

    for i, (label, prompt) in enumerate(prompts, 1):
        print(f"  [{i}/{len(prompts)}] {label or prompt[:40]!r}", file=sys.stderr)
        gen_a = generate(model_a, enc, prompt,
                         max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                         top_k=args.top_k, seed=args.seed, device=args.device)
        gen_b = generate(model_b, enc, prompt,
                         max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                         top_k=args.top_k, seed=args.seed, device=args.device)

        heading = f"## {i}. {label}" if label else f"## Prompt {i}"
        out += [heading, "", "**Prompt** (verbatim):", "", "```", prompt, "```", "",
                "**Model A (full):**", "", "```", gen_a, "```", "",
                "**Model B (redacted):**", "", "```", gen_b, "```", ""]

    text = "\n".join(out)
    if args.output == "-":
        sys.stdout.write(text)
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
