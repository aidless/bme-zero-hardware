#!/usr/bin/env python3
"""Translation parity gate: every number in the English edition must exist in the
Chinese canonical report / release, at the precision it is stated in.

Rationale: translation is a hallucination surface. A number that appears in the
English edition but nowhere in the source is a fabricated claim -- exactly the
failure this project has been auditing for 29 rounds.

Modes:
    python3 bench_translation_parity.py            # run gate, exit 1 on any miss
    python3 bench_translation_parity.py --selftest # prove the gate can fail
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EN = ROOT / "BME-DEEP-DIVE-EN.md"
# Evidence corpus: the Chinese canonical report + release, the per-round verification
# notes, the portfolio archive, and every metrics JSON on disk. The English edition
# itself is excluded so the gate cannot self-certify.
SRC_GLOBS = ["BME-DEEP-DIVE.md", "BME-RELEASE.md", "BME-PORTFOLIO.md",
             "notes/*.md", "data/**/*.json"]

NUM_RE = re.compile(r"[-−]?\d+(?:\.\d+)?")


def norm(s: str) -> str:
    return s.replace("\u2212", "-")


def tokens(text: str):
    """Yield (raw_token, value_or_None, decimals_or_None)."""
    for m in NUM_RE.finditer(norm(text)):
        raw = m.group(0)
        body = raw.lstrip("-")
        dec = len(body.split(".")[1]) if "." in body else 0
        try:
            val = float(raw)
        except ValueError:
            val = None
        yield raw, val, dec


def source_files():
    seen, out = set(), []
    for g in SRC_GLOBS:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and p.name != "BME-DEEP-DIVE-EN.md" and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def build_source():
    exact = set()
    floats = []
    files = source_files()
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for raw, val, dec in tokens(text):
            exact.add(raw)
            exact.add(raw.lstrip("-"))
            if val is not None:
                floats.append(val)
    print(f"[corpus] {len(files)} evidence files")
    return exact, floats


def find_missing(en_text: str, exact, floats):
    missing = []
    for raw, val, dec in tokens(en_text):
        if raw in exact:
            continue
        if dec == 0:
            # integers must match exactly (no "rounds to" for counts)
            if raw.lstrip("-") in exact:
                continue
            missing.append(raw)
            continue
        # decimals: allow rounding to the stated precision
        target = round(val, dec)
        if any(round(f, dec) == target for f in floats):
            continue
        missing.append(raw)
    return missing


def selftest():
    exact, floats = build_source()
    en_text = EN.read_text(encoding="utf-8")

    clean = find_missing(en_text, exact, floats)
    print(f"[selftest] clean run missing={len(clean)}")
    if clean:
        print("  clean run should have no misses; first 10:", clean[:10])

    # red case: inject a number that exists nowhere in the sources
    fake = en_text + "\n\nInjected claim: test AUC reached 0.777777 on an unseen set.\n"
    red = find_missing(fake, exact, floats)
    print(f"[selftest] red run missing={len(red)} sample={red[:5]}")

    ok_clean = len(clean) == 0
    ok_red = "0.777777" in red
    # second red case: integer off by one must fail
    fake2 = en_text + "\n\nInjected count: 77777 cells passed QC.\n"
    red2 = find_missing(fake2, exact, floats)
    ok_red2 = "77777" in red2
    print(f"[selftest] red-int missing={len(red2)} sample={red2[:5]}")

    verdict = ok_clean and ok_red and ok_red2
    print(f"SELFTEST {'PASS' if verdict else 'FAIL'} "
          f"(clean={ok_clean} red_decimal={ok_red} red_int={ok_red2})")
    return 0 if verdict else 1


def main():
    if not EN.exists():
        print(f"FAIL: {EN} not found")
        return 1
    exact, floats = build_source()
    en_text = EN.read_text(encoding="utf-8")
    missing = find_missing(en_text, exact, floats)
    total = sum(1 for _ in tokens(en_text))
    print(f"EN numbers: {total}   source numbers: exact={len(exact)} floats={len(floats)}")
    if missing:
        print(f"PARITY FAIL: {len(missing)} number(s) in EN not found in CN sources:")
        for m in missing[:50]:
            print("  ", m)
        return 1
    print("PARITY PASS: every number in the English edition exists in the Chinese sources")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main())
