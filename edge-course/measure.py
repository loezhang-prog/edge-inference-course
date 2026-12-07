"""Run edge-cli repeatedly and save measurements for weeks 4 and 9–12."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
import subprocess
import sys
from pathlib import Path


def run(exe, model, threads, context, tokens, prompt):
    command = [str(exe), str(model), str(threads), str(context), str(tokens), prompt]
    if sys.platform.startswith("linux") and Path("/usr/bin/time").is_file():
        command = ["/usr/bin/time", "-f", "RSS_KIB %M", *command]
    result = subprocess.run(command, capture_output=True)
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(stderr)
    measurements = {}
    for line in stderr.splitlines():
        if line.startswith("METRICS "):
            measurements.update(json.loads(line.removeprefix("METRICS ")))
        if line.startswith("RSS_KIB "):
            measurements["rss_kib"] = int(line.split()[1])
    if not measurements.get("output_tokens"):
        raise RuntimeError("No generated token measurements:\n" + stderr)
    measurements["output_sha256"] = hashlib.sha256(result.stdout).hexdigest()
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("model", type=Path, nargs="+")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[4])
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024])
    parser.add_argument("--prompt-repeats", type=int, nargs="+", default=[1])
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.threads + args.contexts + args.prompt_repeats + [args.tokens, args.repeats]) < 1:
        parser.error("all numeric parameters must be positive")

    binaries = [("baseline", args.baseline.resolve())]
    if args.candidate:
        binaries.append(("candidate", args.candidate.resolve()))
    rows = []
    cases = itertools.product(args.model, args.threads, args.contexts, args.prompt_repeats)
    for model, threads, context, prompt_repeats in cases:
        model = model.resolve(strict=True)
        prompt = "A short story begins. " * prompt_repeats + "Once upon a time,"
        settings = (model, threads, context, args.tokens, prompt)
        for _, exe in binaries:
            run(exe, *settings)
        for repetition in range(args.repeats):
            paired = []
            order = binaries if repetition % 2 == 0 else reversed(binaries)
            for name, exe in order:
                metrics = run(exe, *settings)
                paired.append({
                    "build": name, "executable": str(exe), "model": str(model),
                    "model_bytes": model.stat().st_size, "threads": threads, "context": context,
                    "prompt_repeats": prompt_repeats, "generation_budget": args.tokens,
                    "repetition": repetition + 1, "rss_kib": None, **metrics,
                })
            outputs_match = len({row["output_sha256"] for row in paired}) == 1
            for row in paired:
                row["paired_output_matches"] = outputs_match if len(paired) == 2 else None
                rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("build", "model", "threads", "context", "prompt_repeats"))
        groups.setdefault(key, []).append(row)
    for (build, model, threads, context, repeats), group in groups.items():
        ttft = statistics.median(row["first_token_ms"] for row in group)
        decode = statistics.median(row["decode_tok_s"] for row in group)
        print(f"{build} {Path(model).name} threads={threads} ctx={context} prompt={repeats}: "
              f"TTFT {ttft:.2f} ms, decode {decode:.2f} tok/s")
    if any(row["paired_output_matches"] is False for row in rows):
        print("A/B text differs on one or more prompts. Inspect the result before comparing performance.")
    print(f"Raw measurements: {args.output}")


if __name__ == "__main__":
    main()
