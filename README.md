# Memory Systems — Memeval Retrieval

[![make.fun](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/c/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/rahmad07/memory-systems-memeval/rank.svg)](https://make.fun/c/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/rahmad07/memory-systems-memeval/reward.svg)](https://make.fun/c/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A small, deterministic memory-retrieval program for the
[Memory Systems Challenge](https://make.fun/c/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
on make.fun. Given one case (`{"events": [...], "request": {...}}`) it
returns the evidence ids a careful reader would cite — or `[]` when the
memory holds no supporting evidence.

## How it works

- **Eligibility gate** (the gold rule): own events only; never superseded,
  archived, resolved, open questions, pinned, or `user:universal`; the
  event must share a domain with the query scope.
- **Scoring**: BM25 over event content plus a name field
  (`canonical_name` + aliases) with exact / prefix / edit-distance /
  trigram matching, so aliases (`GHA`, `k8s`, `Mongo`) and typos
  (`typsecript`) still find their event.
- **Empty gate**: a blank query, a query about open questions, a weak top
  score, or a top event that matches none of the query's rarest matchable
  tokens all mean "no evidence" → `[]`. A "which city" question is
  answered from a capitalised, name-like event.
- Stdlib only, no network, deterministic; top 10 by score, ties by
  recency then id.

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json
```

## Score

- **95 / 100** on the 77 public dev cases (verified with the kit's own
  checker). The four misses are boundary cases where the reference says
  no evidence exists even though a topical match is present.
- Dev-set baselines for comparison: `null` 41, BM25-all 58,
  BM25-eligible-only 73; hidden baselines: `null` 27, `bm25` 65.

Public dev cases come from
[PrecisionMemBench](https://github.com/) via the memeval suite (both MIT),
included in the competition kit.
