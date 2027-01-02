#!/usr/bin/env python3
"""Reads a Hex swipe report (copied from Keyboard > Swipe report) or raw swipes.tsv
locally on the owner's machine and classifies misses to decide v24 priorities.

Privacy: reads only local files or stdin, makes no network calls, and supports
--redact to emit only aggregate counts, key-region offsets, and ceilings with
zero typed words.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import re
import struct
import sys
import unicodedata
from collections import Counter, defaultdict
from typing import Iterable

DEFAULT_HEXTM = (
    pathlib.Path(__file__).resolve().parents[2]
    / "app"
    / "src"
    / "main"
    / "assets"
    / "typing"
    / "en.hextm"
)

QWERTY_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
LEFT_EDGE = set("qazwsx")
RIGHT_EDGE = set("ujmikolp")

ENGLISH_CONTRACTIONS = {
    "i'm", "don't", "it's", "i'll", "can't", "that's", "didn't", "you're", "i've", "doesn't",
    "isn't", "there's", "let's", "won't", "what's", "he's", "she's", "wasn't", "i'd", "we're",
    "they're", "haven't", "couldn't", "wouldn't", "aren't", "you'll", "we'll", "shouldn't",
    "you've", "he'll", "she'll", "they'll", "they've", "they'd", "we've", "we'd", "you'd",
    "he'd", "she'd", "hasn't", "hadn't", "weren't", "ain't", "mustn't", "mightn't", "needn't",
    "shan't", "y'all", "who's", "who'll", "who'd", "who've", "where's", "when's", "why's",
    "how's", "here's", "that'll", "that'd", "there'll", "there'd", "it'll", "it'd", "o'clock",
    "ma'am", "c'mon", "let's",
}

HEADER_RE = re.compile(r"^Hex swipe report,\s+Hex\s+(.+?),\s+since\s+(\S+)\s*$")
MODE_RE = re.compile(
    r"^(.+?):\s+(\d+)\s+swipes,\s+(\d+)\s+misread\s+\(([0-9.]+)%\):\s+"
    r"(\d+)\s+picked another word \(sure\),\s+"
    r"(\d+)\s+deleted and replaced \(likely\)\.\s+"
    r"(\d+)\s+only deleted \(unsure, not counted\)\.\s*$"
)
LM_RE = re.compile(
    r"^Larger swipe language model:\s+(\d+)\s+swipes tried,\s+(\d+)\s+in time,\s+(\d+)\s+over 50 ms \(old way answered\)\.\s*$"
)
ENTRY_RE = re.compile(
    r"^(.+?)\s+(?:→|->)\s+(.+?)\s+·\s+"
    r"(picked another word \(sure\)|deleted it and wrote another \(likely\)|deleted it and replaced \(likely\)|only deleted it \(unsure\))\s+·\s+"
    r"(?:(choice (\d+) in the strip|not in the strip)\s+·\s+)?"
    r"start\s+([0-9.]+|\?),\s+end\s+([0-9.]+|\?)\s+·\s+"
    r"(\d+)\s+dp,\s+(.+?)\s+·\s+(\S+)\s*$"
)

SIGN_MAP = {
    "picked another word (sure)": "Picked",
    "deleted it and wrote another (likely)": "Replaced",
    "deleted it and replaced (likely)": "Replaced",
    "only deleted it (unsure)": "Deleted",
}


@dataclasses.dataclass(frozen=True)
class ModeStats:
    mode: str
    total: int
    misread: int
    picked: int
    replaced: int
    deleted: int

    @property
    def first_try_right(self) -> int:
        return max(0, self.total - self.misread - self.deleted)

    @property
    def misread_rate(self) -> float:
        return (self.misread / self.total) if self.total > 0 else 0.0


@dataclasses.dataclass(frozen=True)
class SwipeEntry:
    sign: str
    word: str
    became: str
    place: int
    start_off: float | None
    end_off: float | None
    width_dp: int
    mode: str
    day: str
    has_path: bool = False


@dataclasses.dataclass(frozen=True)
class SwipeLmTiming:
    tried: int
    in_time: int
    timed_out: int


@dataclasses.dataclass(frozen=True)
class ParsedReport:
    version: str
    since: str
    modes: list[ModeStats]
    entries: list[SwipeEntry]
    source_kind: str
    swipe_lm: SwipeLmTiming | None = None


class HxtmLexicon:
    """Minimal read-only HXTM v3 word and unigram-cost reader."""

    def __init__(self, words: dict[str, float]):
        self._words = words

    @classmethod
    def load(cls, path: pathlib.Path) -> "HxtmLexicon":
        data = path.read_bytes()
        magic, version, n_words, n_pairs, blob_bytes, alphabet = struct.unpack_from("<4sIIIII", data, 0)
        if magic != b"HXTM" or version != 3:
            raise ValueError(f"Unsupported typing model format in {path}")
        chars = [""] * (alphabet + 1)
        for i in range(alphabet):
            off = 28 + i * 8
            cp, code = struct.unpack_from("<IB", data, off)
            chars[code] = chr(cp)
        starts_off = 28 + 8 * alphabet
        uni_off = starts_off + 4 * (n_words + 1)
        rows_off = (uni_off + n_words + 3) & ~3
        seconds_off = rows_off + 4 * (n_words + 1)
        bi_off = seconds_off + 4 * n_pairs
        blob_off = bi_off + n_pairs
        if blob_off + blob_bytes != len(data):
            raise ValueError(f"Truncated HXTM file: {path}")

        starts = struct.unpack_from(f"<{n_words + 1}I", data, starts_off)
        words: dict[str, float] = {}
        for i in range(n_words):
            s0, s1 = starts[i], starts[i + 1]
            text = "".join(chars[b] for b in data[blob_off + s0 : blob_off + s1])
            words[text] = data[uni_off + i] * 0.125
        return cls(words)

    def normalize(self, word: str) -> str:
        return word.strip().lower().replace("\u2019", "'")

    def in_vocab(self, word: str) -> bool:
        w = self.normalize(word)
        return w in self._words or w in ENGLISH_CONTRACTIONS

    def unigram_cost(self, word: str) -> float | None:
        w = self.normalize(word)
        if w in self._words:
            return self._words[w]
        if w in ENGLISH_CONTRACTIONS:
            return 7.5
        return None


def _parse_float_opt(text: str) -> float | None:
    return None if text == "?" else float(text)


def _key_distance_from_tsv(word: str, keys_str: str, pts_str: str, px: float, py: float, end: bool) -> float | None:
    letters = [ch for ch in word if ch.isalpha()]
    if not letters or px <= 0 or py <= 0:
        return None
    target = letters[-1] if end else letters[0]
    low = target.lower()
    plain = unicodedata.normalize("NFD", low)[0]
    keymap: dict[str, tuple[float, float]] = {}
    for item in keys_str.split(";"):
        parts = item.split(",")
        if len(parts) == 3:
            keymap[chr(int(parts[0]))] = (float(parts[1]), float(parts[2]))
    kp = keymap.get(low) or keymap.get(plain)
    if kp is None:
        return None
    pts = pts_str.split(";")
    if not pts:
        return None
    pt = pts[-1] if end else pts[0]
    coords = pt.split(",")
    if len(coords) < 2:
        return None
    x, y = float(coords[0]), float(coords[1])
    return math.hypot((x - kp[0]) / px, (y - kp[1]) / py)


def parse_report_text(text: str) -> ParsedReport:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty swipe report")

    if lines[0].split("\t")[0] in {"Right", "Picked", "Replaced", "Deleted"} and len(lines[0].split("\t")) == 11:
        return parse_swipes_tsv(lines)

    version = "unknown"
    since = "unknown"
    modes: list[ModeStats] = []
    entries: list[SwipeEntry] = []
    swipe_lm: SwipeLmTiming | None = None

    for ln in lines:
        m = HEADER_RE.match(ln)
        if m:
            version, since = m.group(1), m.group(2)
            continue
        m = LM_RE.match(ln)
        if m:
            swipe_lm = SwipeLmTiming(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            continue
        m = MODE_RE.match(ln)
        if m:
            modes.append(
                ModeStats(
                    mode=m.group(1),
                    total=int(m.group(2)),
                    misread=int(m.group(3)),
                    picked=int(m.group(5)),
                    replaced=int(m.group(6)),
                    deleted=int(m.group(7)),
                )
            )
            continue
        m = ENTRY_RE.match(ln)
        if m:
            became_raw = m.group(2).strip()
            became = "" if became_raw == "(nothing)" else became_raw
            sign = SIGN_MAP[m.group(3)]
            place = int(m.group(5)) if m.group(5) else 0
            entries.append(
                SwipeEntry(
                    sign=sign,
                    word=m.group(1).strip(),
                    became=became,
                    place=place,
                    start_off=_parse_float_opt(m.group(6)),
                    end_off=_parse_float_opt(m.group(7)),
                    width_dp=int(m.group(8)),
                    mode=m.group(9).strip(),
                    day=m.group(10).strip(),
                    has_path=False,
                )
            )

    if not modes and not entries:
        raise ValueError("No Hex swipe report header, mode summary, or miss lines recognized")
    return ParsedReport(version=version, since=since, modes=modes, entries=entries, source_kind="copied_report", swipe_lm=swipe_lm)


SWIPE_LOG_SHARE = 5  # SwipeLog keeps 1 in 5 Right swipes and all non-Right swipes (up to LIMIT=500 each)


def parse_counts_tsv(lines: Iterable[str]) -> tuple[str, list[ModeStats]]:
    since = "unknown"
    modes: list[ModeStats] = []
    for raw in lines:
        f = raw.rstrip("\n").split("\t")
        if not f or not f[0]:
            continue
        if f[0] == "since" and len(f) >= 2:
            since = f[1]
        elif len(f) >= 5:
            right, picked, replaced, deleted = int(f[1]), int(f[2]), int(f[3]), int(f[4])
            total = right + picked + replaced + deleted
            modes.append(
                ModeStats(
                    mode=f[0],
                    total=total,
                    misread=picked + replaced,
                    picked=picked,
                    replaced=replaced,
                    deleted=deleted,
                )
            )
    return since, modes


def parse_lm_tsv(text: str) -> SwipeLmTiming | None:
    f = text.strip().split("\t")
    if len(f) >= 3:
        return SwipeLmTiming(int(f[0]), int(f[1]), int(f[2]))
    return None


def parse_swipes_tsv(
    lines: Iterable[str],
    counts_lines: Iterable[str] | None = None,
    lm_text: str | None = None,
) -> ParsedReport:
    entries: list[SwipeEntry] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    days: list[str] = []
    for raw in lines:
        f = raw.rstrip("\n").split("\t")
        if len(f) != 11:
            continue
        sign, word, became, place_s, day, mode, width_s, px_s, py_s, keys_s, pts_s = f
        if sign not in {"Right", "Picked", "Replaced", "Deleted"}:
            continue
        counts[mode][sign] += 1
        days.append(day)
        if sign != "Right":
            target = became or word
            px, py = float(px_s), float(py_s)
            entries.append(
                SwipeEntry(
                    sign=sign,
                    word=word,
                    became=became,
                    place=int(place_s),
                    start_off=_key_distance_from_tsv(target, keys_s, pts_s, px, py, end=False),
                    end_off=_key_distance_from_tsv(target, keys_s, pts_s, px, py, end=True),
                    width_dp=int(width_s),
                    mode=mode,
                    day=day,
                    has_path=True,
                )
            )
    swipe_lm = parse_lm_tsv(lm_text) if lm_text else None
    if counts_lines is not None:
        since, modes = parse_counts_tsv(counts_lines)
        source_kind = "swipes_tsv+counts_tsv"
    else:
        # SwipeLog retains 1 in SHARE (5) Right swipes and all misreads (capped at LIMIT=500 each).
        # Weight Right rows by SHARE so miss rates are not inflated ~5x when counts.tsv is absent.
        since = min(days) if days else "unknown"
        modes = [
            ModeStats(
                mode=mode,
                total=c["Right"] * SWIPE_LOG_SHARE + c["Picked"] + c["Replaced"] + c["Deleted"],
                misread=c["Picked"] + c["Replaced"],
                picked=c["Picked"],
                replaced=c["Replaced"],
                deleted=c["Deleted"],
            )
            for mode, c in sorted(counts.items())
        ]
        source_kind = "swipes_tsv_estimated"
    return ParsedReport(
        version="tsv",
        since=since,
        modes=modes,
        entries=entries,
        source_kind=source_kind,
        swipe_lm=swipe_lm,
    )


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def required_n_for_margin(p: float, margin: float = 0.03, z: float = 1.96) -> int:
    p_eff = max(0.05, min(0.95, p))
    return int(math.ceil((z * z * p_eff * (1.0 - p_eff)) / (margin * margin)))


def percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * q))
    return s[idx]


def key_region(word: str, end: bool) -> str | None:
    letters = [ch.lower() for ch in word if ch.isalpha()]
    if not letters:
        return None
    ch = unicodedata.normalize("NFD", letters[-1] if end else letters[0])[0]
    if ch in LEFT_EDGE:
        return "left_edge"
    if ch in RIGHT_EDGE:
        return "right_edge"
    if "a" <= ch <= "z":
        return "center"
    return None


def classify_miss(entry: SwipeEntry, lexicon: HxtmLexicon | None, offset_threshold: float = 0.6) -> str:
    if entry.sign == "Deleted" or not entry.became:
        return "deleted_unsure"
    if entry.place > 0:
        return "in_strip"
    if lexicon is not None and not lexicon.in_vocab(entry.became):
        return "oov"
    s_far = entry.start_off is not None and entry.start_off >= offset_threshold
    e_far = entry.end_off is not None and entry.end_off >= offset_threshold
    if s_far or e_far:
        return "endpoint_offset"
    return "shape_or_freq"


def analyze(report: ParsedReport, lexicon: HxtmLexicon | None, offset_threshold: float = 0.6) -> dict:
    total_swipes = sum(m.total for m in report.modes)
    total_misread = sum(m.misread for m in report.modes)
    total_deleted = sum(m.deleted for m in report.modes)

    confirmed = [e for e in report.entries if e.sign in {"Picked", "Replaced"} and e.became]
    buckets: Counter[str] = Counter()
    start_offs: list[float] = []
    end_offs: list[float] = []
    region_offs: dict[str, list[float]] = defaultdict(list)
    key_offs: dict[str, list[float]] = defaultdict(list)
    freq_gaps: list[float] = []
    strip_places: Counter[int] = Counter()
    by_mode_buckets: dict[str, Counter[str]] = defaultdict(Counter)

    for e in confirmed:
        cat = classify_miss(e, lexicon, offset_threshold)
        buckets[cat] += 1
        by_mode_buckets[e.mode][cat] += 1
        if e.place > 0:
            strip_places[e.place] += 1
        if e.start_off is not None:
            start_offs.append(e.start_off)
            reg = key_region(e.became, end=False)
            if reg:
                region_offs[reg].append(e.start_off)
            letters = [ch.lower() for ch in e.became if ch.isalpha()]
            if letters:
                key_offs[letters[0]].append(e.start_off)
        if e.end_off is not None:
            end_offs.append(e.end_off)
            reg = key_region(e.became, end=True)
            if reg:
                region_offs[reg].append(e.end_off)
            letters = [ch.lower() for ch in e.became if ch.isalpha()]
            if letters:
                key_offs[letters[-1]].append(e.end_off)
        if lexicon is not None:
            c_word = lexicon.unigram_cost(e.word)
            c_became = lexicon.unigram_cost(e.became)
            if c_word is not None and c_became is not None:
                freq_gaps.append(c_became - c_word)

    n_conf = len(confirmed)
    in_strip_share = buckets["in_strip"] / n_conf if n_conf else 0.0
    offset_share = buckets["endpoint_offset"] / n_conf if n_conf else 0.0
    oov_share = buckets["oov"] / n_conf if n_conf else 0.0

    # Potential percentage-point ceiling on total swipes (scaling confirmed sample to total_misread)
    overall_miss_pp = 100.0 * total_misread / total_swipes if total_swipes else 0.0
    lm_ceiling_pp = overall_miss_pp * in_strip_share
    offset_ceiling_pp = overall_miss_pp * offset_share
    oov_ceiling_pp = overall_miss_pp * oov_share

    if total_swipes < 50 or n_conf < 10:
        verdict = "collect_more"
        reason = f"Only {total_swipes} total swipes ({n_conf} confirmed misses); collect at least 100 swipes before choosing."
    elif lm_ceiling_pp >= max(3.0, offset_ceiling_pp + 1.0):
        verdict = "larger_lm_first"
        reason = (
            f"Reranking already-decoded strip choices has the larger ceiling "
            f"({buckets['in_strip']}/{n_conf} misses = up to +{lm_ceiling_pp:.1f} pp vs "
            f"+{offset_ceiling_pp:.1f} pp from endpoint offsets)."
        )
    elif offset_ceiling_pp >= max(2.5, lm_ceiling_pp + 1.0):
        verdict = "thumb_learning_first"
        reason = (
            f"Large start/end key offsets dominate misses "
            f"({buckets['endpoint_offset']}/{n_conf} misses = up to +{offset_ceiling_pp:.1f} pp vs "
            f"+{lm_ceiling_pp:.1f} pp from strip reranking)."
        )
    else:
        verdict = "close_call"
        reason = (
            f"Strip reranking (up to +{lm_ceiling_pp:.1f} pp) and endpoint offsets "
            f"(up to +{offset_ceiling_pp:.1f} pp) are close; replay on full paths from swipes.tsv if available."
        )

    return {
        "version": report.version,
        "since": report.since,
        "source_kind": report.source_kind,
        "total_swipes": total_swipes,
        "total_misread": total_misread,
        "total_deleted": total_deleted,
        "overall_miss_pp": overall_miss_pp,
        "modes": report.modes,
        "confirmed_entries": n_conf,
        "buckets": buckets,
        "by_mode_buckets": by_mode_buckets,
        "strip_places": strip_places,
        "start_offs": start_offs,
        "end_offs": end_offs,
        "region_offs": region_offs,
        "key_offs": key_offs,
        "freq_gaps": freq_gaps,
        "lm_ceiling_pp": lm_ceiling_pp,
        "offset_ceiling_pp": offset_ceiling_pp,
        "oov_ceiling_pp": oov_ceiling_pp,
        "verdict": verdict,
        "reason": reason,
        "confirmed": confirmed,
        "swipe_lm": report.swipe_lm,
    }


def format_report(summary: dict, redact: bool = False) -> str:
    out: list[str] = []
    out.append(
        f"Swipe report analysis ({summary['source_kind']}, Hex {summary['version']}, since {summary['since']})"
    )
    if redact:
        out.append("Privacy mode: REDACTED (no typed words included)")
    if summary["source_kind"] == "swipes_tsv_estimated":
        out.append(
            "WARNING: counts.tsv not supplied; Right rows in swipes.tsv were weighted 5x "
            "(SwipeLog keeps 1 in 5 Right swipes, capped at 500 per kind). Pass --counts counts.tsv for exact totals."
        )

    out.append("")
    out.append("1. Overall & Per-Mode Counts")
    for m in summary["modes"]:
        lo, hi = wilson_ci(m.misread, m.total)
        need = required_n_for_margin(m.misread_rate, 0.03)
        more = max(0, need - m.total)
        out.append(
            f"  - {m.mode}: {m.total} swipes, {m.misread} misread ({100*m.misread_rate:.1f}%, "
            f"95% CI {100*lo:.1f}-{100*hi:.1f}%): {m.picked} picked, {m.replaced} replaced, "
            f"{m.deleted} deleted-only. (±3 pp CI needs ~{need} swipes; {more} more)"
        )

    if summary.get("swipe_lm") is not None:
        lm = summary["swipe_lm"]
        pct_to = (100.0 * lm.timed_out / lm.tried) if lm.tried else 0.0
        out.append(
            f"  - Larger swipe LM: {lm.tried} tried, {lm.in_time} in time, {lm.timed_out} over 50 ms ({pct_to:.1f}% fell back to old way)"
        )

    n = summary["confirmed_entries"]
    b = summary["buckets"]
    out.append("")
    out.append(f"2. Root-Cause Breakdown ({n} confirmed misread entries in report)")
    if n > 0:
        for key, label in [
            ("in_strip", "Already in strip (choice 1-3 -> LM reranking ceiling)"),
            ("endpoint_offset", "Not in strip, start/end >= 0.6 keys off (thumb offset ceiling)"),
            ("oov", "Not in strip, OOV (missing from en.hextm + contractions)"),
            ("shape_or_freq", "Not in strip, endpoints < 0.6 keys off (shape / frequency)"),
        ]:
            cnt = b[key]
            out.append(f"  - {label}: {cnt}/{n} ({100.0*cnt/n:.1f}%)")
        if summary["strip_places"]:
            places = ", ".join(f"choice {k}: {v}" for k, v in sorted(summary["strip_places"].items()))
            out.append(f"  - Strip positions: {places}")
        out.append(
            f"  - Ceilings on total swipes: LM reranking <= +{summary['lm_ceiling_pp']:.1f} pp | "
            f"endpoint offset <= +{summary['offset_ceiling_pp']:.1f} pp | "
            f"OOV <= +{summary['oov_ceiling_pp']:.1f} pp"
        )
    else:
        out.append("  - No confirmed misread entries to classify.")

    out.append("")
    out.append("3. Endpoint Key Distances (keys from right word's first/last key)")
    if summary["start_offs"]:
        out.append(
            f"  - Start offset: med={percentile(summary['start_offs'], 0.5):.2f}, "
            f"p75={percentile(summary['start_offs'], 0.75):.2f}, "
            f"p90={percentile(summary['start_offs'], 0.9):.2f}"
        )
    if summary["end_offs"]:
        out.append(
            f"  - End offset:   med={percentile(summary['end_offs'], 0.5):.2f}, "
            f"p75={percentile(summary['end_offs'], 0.75):.2f}, "
            f"p90={percentile(summary['end_offs'], 0.9):.2f}"
        )
    for reg in ("left_edge", "center", "right_edge"):
        vals = summary["region_offs"].get(reg, [])
        if vals:
            out.append(
                f"  - Region {reg:10s} (n={len(vals):3d}): med={percentile(vals, 0.5):.2f}, "
                f"p90={percentile(vals, 0.9):.2f}"
            )
    if summary["freq_gaps"]:
        pos = sum(1 for g in summary["freq_gaps"] if g > 0.5)
        out.append(
            f"  - Frequency bias (cost(right) - cost(wrong)): med={percentile(summary['freq_gaps'], 0.5):+.2f} nats "
            f"({pos}/{len(summary['freq_gaps'])} misses favored a commoner word by >0.5 nats)"
        )

    out.append("")
    out.append(f"4. v24 Decision Signal: {summary['verdict']}")
    out.append(f"  - {summary['reason']}")

    if not redact and summary["confirmed"]:
        out.append("")
        out.append("5. Local-Only Per-Key Offsets (top 8 worst endpoint keys, n>=2)")
        ranked_keys = [
            (sum(v) / len(v), len(v), k)
            for k, v in summary["key_offs"].items()
            if len(v) >= 2
        ]
        ranked_keys.sort(reverse=True)
        for avg, cnt, k in ranked_keys[:8]:
            out.append(f"  - key '{k}': mean={avg:.2f} keys (n={cnt})")

    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a Hex swipe report or swipes.tsv locally.")
    parser.add_argument("input", nargs="?", default="-", help="Path to copied report text or swipes.tsv (default: stdin)")
    parser.add_argument("--counts", type=pathlib.Path, default=None, help="Optional counts.tsv for exact totals alongside swipes.tsv")
    parser.add_argument("--model", type=pathlib.Path, default=DEFAULT_HEXTM, help="Path to en.hextm")
    parser.add_argument("--offset-threshold", type=float, default=0.6, help="Key-distance cutoff for endpoint offset")
    parser.add_argument("--redact", action="store_true", help="Emit aggregate statistics only, zero user words")
    args = parser.parse_args(argv)

    if args.input == "-":
        text = sys.stdin.read()
        counts_lines = args.counts.read_text(encoding="utf-8").splitlines() if args.counts and args.counts.is_file() else None
        lm_text = None
    else:
        in_path = pathlib.Path(args.input)
        text = in_path.read_text(encoding="utf-8")
        cpath = args.counts if args.counts is not None else in_path.with_name("counts.tsv")
        counts_lines = cpath.read_text(encoding="utf-8").splitlines() if cpath.is_file() else None
        lpath = in_path.with_name("lm.tsv")
        lm_text = lpath.read_text(encoding="utf-8") if lpath.is_file() else None

    first_nonempty = next((ln for ln in text.splitlines() if ln.strip()), "")
    if len(first_nonempty.split("\t")) == 11:
        report = parse_swipes_tsv(text.splitlines(), counts_lines=counts_lines, lm_text=lm_text)
    else:
        report = parse_report_text(text)
    lexicon = HxtmLexicon.load(args.model) if args.model.is_file() else None
    summary = analyze(report, lexicon, offset_threshold=args.offset_threshold)
    print(format_report(summary, redact=args.redact))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
