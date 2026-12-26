#!/usr/bin/env python3
"""Detect repetition loops in generated traces.

A generation that hits the length cap can be two very different things: genuine
long reasoning that did not converge, or a degenerate repetition loop.  Only the
second supports the claim that evicting the wrong tokens breaks generation, so
this measures it instead of assuming it.

Metric: the fraction of word n-grams that are repeats.  Normal prose reuses some
phrases; a loop reuses almost everything.

    rep < 0.30   normal
    0.30-0.60    repetitive, worth reading
    > 0.60       almost certainly a loop

Also reported per problem: whether the run hit the cap, and whether compression
had fired by then -- a loop in a trace that never triggered compression cannot
have been caused by eviction, and rules the problem out as evidence.

    python3 tools/check_loops.py <results-dir> --max-length 16384
    python3 tools/check_loops.py <results-dir> --max-length 16384 --show 3
"""

import argparse
import json
import os
import re

BUFFER = 128
NGRAM = 10


def budget_from_name(name):
    if "fullkv" in name.lower():
        return None
    m = re.search(r"b(\d+)", name)
    return int(m.group(1)) if m else None


def repetition(text, n=NGRAM, tail_words=None):
    """Fraction of n-grams that are not the first occurrence.

    Measured over the whole trace this dilutes badly: a loop that starts at word
    12,000 of 16,000 leaves most of the trace clean and scores low.  Passing
    tail_words restricts the window to the end, which is where loops live -- a
    real collapse never recovers, so the tail is the discriminating region.
    """
    words = text.split()
    if tail_words:
        words = words[-tail_words:]
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def loop_unit(text, max_words=400):
    """Best-effort: the repeating unit at the tail, if there is one."""
    words = text.split()[-max_words:]
    for size in range(3, 80):
        if len(words) < size * 3:
            break
        unit = words[-size:]
        if words[-size * 3:-size * 2] == unit and words[-size * 2:-size] == unit:
            return " ".join(unit)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument("--show", type=int, default=2,
                    help="print the tail of this many worst offenders per run")
    ap.add_argument("--tail-chars", type=int, default=600)
    ap.add_argument("--tail-words", type=int, default=800,
                    help="window at the end of the trace for the tail repetition score")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.directory) if f.endswith(".jsonl"))

    for f in files:
        budget = budget_from_name(f)
        rows = [json.loads(l) for l in open(os.path.join(args.directory, f)) if l.strip()]

        scored = []
        for r in rows:
            text = r.get("output") or ""
            total = r.get("prefill_tokens", 0) + r.get("output_tokens", 0)
            fired = budget is not None and total >= budget + BUFFER
            scored.append({
                "idx": r.get("sample_idx"),
                "tok": r.get("output_tokens", 0),
                "capped": total >= args.max_length,
                "fired": fired,
                "rep": repetition(text),
                "rep_tail": repetition(text, tail_words=args.tail_words),
                "unit": loop_unit(text),
                "text": text,
            })

        capped = [s for s in scored if s["capped"]]
        # A trace counts as a loop on the tail measure or on a detected verbatim
        # repeating unit -- the unit catches loops the ratio dilutes.
        loops = [s for s in scored if s["rep_tail"] > 0.6 or s["unit"]]

        print(f"\n### {f}")
        print(f"budget: {budget if budget else '—'} · "
              f"{len(capped)}/{len(scored)} hit the cap · "
              f"{len(loops)}/{len(scored)} look like loops")

        interesting = sorted(
            [s for s in scored if s["capped"] or s["rep_tail"] > 0.30 or s["unit"]],
            key=lambda s: -s["rep_tail"])
        if interesting:
            print("\n| sample_idx | tokens | capped | compression fired "
                  "| rep (all) | rep (tail) | repeating unit |")
            print("|" + "---|" * 7)
            for s in interesting:
                print("| {} | {} | {} | {} | {:.2f} | {:.2f} | {} |".format(
                    s["idx"], s["tok"], "yes" if s["capped"] else "no",
                    "yes" if s["fired"] else ("no" if budget else "n/a"),
                    s["rep"], s["rep_tail"], "**yes**" if s["unit"] else "no"))

        for s in interesting[:args.show]:
            unit = s["unit"]
            print(f"\n--- {f} sample_idx {s['idx']} · rep_tail {s['rep_tail']:.2f} · "
                  f"{s['tok']} tokens · tail ---")
            print(s["text"][-args.tail_chars:].replace("\n", " ⏎ "))
            if unit:
                print(f"\n  repeating unit detected: {unit[:200]!r}")


if __name__ == "__main__":
    main()
