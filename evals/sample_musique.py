"""Draw a fixed, hop-stratified MuSiQue sample and split it into dev and test.

Input is a local MuSiQue answerable validation file in JSONL form, for example
``musique_ans_v1.0_dev.jsonl`` from the MuSiQue release. Output is
``evals/musique_sample.json``: question IDs only, never question text, plus the
source file's SHA-256 so a rerun can confirm it used the same file.

    python -m evals.sample_musique --data-file /path/to/musique_ans_v1.0_dev.jsonl

The same file and seed always give the same IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

SEED = 20261214
TOTAL = 200
DEV = 50
HOP_PATTERN = re.compile(r"^(\d)hop")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "musique_sample.json"


def hop_count(record: dict) -> int:
    """Hop count from the MuSiQue ID prefix, else from the decomposition length."""
    match = HOP_PATTERN.match(str(record.get("id", "")))
    if match:
        return int(match.group(1))
    return len(record.get("question_decomposition") or []) or 0


def read_records(path: Path) -> List[dict]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"line {line_number} is not JSON: {error.msg}") from None
            if not isinstance(record, dict) or not record.get("id"):
                raise ValueError(f"line {line_number} has no question id")
            records.append(record)
    return records


def _allocate(sizes: Dict[int, int], total: int) -> Dict[int, int]:
    """Largest-remainder allocation of ``total`` across groups, capped at group size."""
    available = sum(sizes.values())
    if available < total:
        raise ValueError(f"only {available} eligible questions; need {total}")
    exact = {hop: total * size / available for hop, size in sizes.items()}
    counts = {hop: min(int(value), sizes[hop]) for hop, value in exact.items()}
    order = sorted(sizes, key=lambda hop: (exact[hop] - int(exact[hop]), -hop), reverse=True)
    while sum(counts.values()) < total:
        for hop in order:
            if sum(counts.values()) == total:
                break
            if counts[hop] < sizes[hop]:
                counts[hop] += 1
    return counts


def draw_sample(records: Iterable[dict], total: int = TOTAL, dev: int = DEV, seed: int = SEED) -> dict:
    """Return {"dev": [...], "test": [...], "hops": {...}} with IDs stratified by hop count."""
    if not 0 < dev < total:
        raise ValueError("dev must be between 1 and total - 1")
    groups: Dict[int, List[str]] = defaultdict(list)
    seen = set()
    for record in records:
        if record.get("answerable") is False:
            continue
        hops = hop_count(record)
        if hops not in (2, 3, 4):
            continue
        qid = str(record["id"])
        if qid in seen:
            raise ValueError(f"duplicate question id {qid}")
        seen.add(qid)
        groups[hops].append(qid)

    rng = random.Random(seed)
    chosen = _allocate({hop: len(ids) for hop, ids in groups.items()}, total)
    dev_share = _allocate(chosen, dev)
    split = {"dev": [], "test": []}
    hops_by_id: Dict[str, int] = {}
    for hop in sorted(groups):
        picked = rng.sample(sorted(groups[hop]), chosen[hop])
        split["dev"].extend(picked[:dev_share[hop]])
        split["test"].extend(picked[dev_share[hop]:])
        hops_by_id.update({qid: hop for qid in picked})
    return {
        "dev": sorted(split["dev"]),
        "test": sorted(split["test"]),
        "hop_counts": {
            name: {str(h): sum(1 for q in ids if hops_by_id[q] == h) for h in sorted(chosen)}
            for name, ids in split.items()
        },
    }


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.data_file.is_file():
        parser.error(f"--data-file is not a readable file: {args.data_file}")

    digest = hashlib.sha256(args.data_file.read_bytes()).hexdigest()
    sample = draw_sample(read_records(args.data_file))
    payload = {
        "source_file": args.data_file.name,
        "source_sha256": digest,
        "seed": SEED,
        "total": TOTAL,
        **sample,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(sample['dev'])} dev and {len(sample['test'])} test IDs to {args.output}")


if __name__ == "__main__":
    main()
