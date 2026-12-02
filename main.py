#!/usr/bin/env python3
"""Memory retrieval for the make.fun Memory Systems Challenge.

Approach (memeval / PrecisionMemBench gold rule, no model calls, stdlib only):
1. Eligibility gate, exactly the gold rule: own events only, not superseded /
   archived / resolved, not open questions, not pinned, not user:universal,
   and sharing a domain with the query scope (events with no scope are in
   every scope). Gold is always a subset of this set on the public suite.
2. Score the eligible events: BM25 over content plus a name field
   (canonical_name + aliases) where each query token takes its best
   exact / prefix / edit-distance / trigram match. Name matches carry the
   alias, abbreviation ("GHA", "k8s") and typo ("typsecript") cases.
3. Empty gate: a blank query, no eligible events, a query that asks for
   open questions / unresolved items, a top score under the threshold, or a
   top event that matches none of the query's rarest matchable tokens all
   mean "no evidence", so the answer is []. A "which city" question is
   answered from a name-like (capitalised, not a weekday/month) event.
4. Otherwise return the top 10 by score, ties broken by recency, then id,
   so two runs on the same case write identical bytes.

Reads one case ({"events": [...], "request": {...}}) and writes a JSON
array of evidence ids. With no arguments it reads the single file in
/input and writes /output/<id>.out; with arguments it takes input and
output paths instead. Standard library only, deterministic, no network.
"""
import json
import math
import os
import re
import sys
from collections import Counter

STOP = set("a an the is are was were be been being to of in on at for with by from as and or not no how what when where which who whom whose should i my me you your he she it its we they them this that these those there here do does did can could will would should may might must have has had am than then so such very just only also about into over under out up down off".split())
META = re.compile(r"open questions?|\b(unresolved|outstanding)\b")
CITY = re.compile(r"\b(which|what) city\b|\bwhere\b.{0,25}\blive\b")
DAYS = set("monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december".split())
NAME_W = 2.5
TRIG = 0.4
THRESH = 2.0
CITY_BONUS = 5.0


def toks(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def qtok(s):
    return [t for t in toks(s) if t not in STOP]


_TRI = {}
_SIM = {}


def tri(s):
    got = _TRI.get(s)
    if got is None:
        s2 = "#" + s + "#"
        got = {s2[i:i + 3] for i in range(len(s2) - 2)}
        _TRI[s] = got
    return got


def lev(a, b, cap=2):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = cap + 1
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            if v < best:
                best = v
        if best > cap:
            return cap + 1
        prev = cur
    return prev[len(b)]


def sim(a, b):
    key = (a, b)
    got = _SIM.get(key)
    if got is not None:
        return got
    v = _sim(a, b)
    _SIM[key] = v
    return v


def _sim(a, b):
    if a == b:
        return 1.0
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return 0.85
    if len(a) >= 6 and len(b) >= 6 and a[0] == b[0]:
        d = lev(a, b)
        if d <= 2:
            return 1.0 - d / max(len(a), len(b))
    ta, tb = tri(a), tri(b)
    j = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
    return j if j >= TRIG else 0.0


def elig(ev, req):
    a = ev.get("attributes") or {}
    if ev.get("owner") != req.get("user"):
        return False
    if a.get("epistemic_status") in ("superseded", "archived"):
        return False
    if a.get("superseded_by") or a.get("resolved_at"):
        return False
    if a.get("type") == "open_question" or a.get("pinned"):
        return False
    sc = a.get("scope")
    if sc and "user:universal" in sc:
        return False
    qs = req.get("scope") or []
    if qs and sc and not (set(sc) & set(qs)):
        return False
    return True


def names(ev):
    a = ev.get("attributes") or {}
    out = [t for t in toks(a.get("canonical_name") or "") if t not in STOP]
    for x in (a.get("aliases") or []):
        out += [t for t in toks(x) if t not in STOP]
    return out


def proper(content):
    for i, w in enumerate(re.findall(r"[A-Za-z][A-Za-z0-9']*", content or "")):
        if i > 0 and any(c.isupper() for c in w) and not w.isupper() and len(w) >= 3:
            if w.lower() not in DAYS:
                return True
    return False


def retrieve(data):
    req = data.get("request") or {}
    q = qtok(req.get("query", ""))
    if not q:
        return []
    events = data.get("events") or []
    el = [e for e in events if elig(e, req)]
    if not el:
        return []
    ql = (req.get("query", "") or "").lower()
    if META.search(ql):
        return []
    qset = sorted(set(q))
    docs = [qtok(e.get("content", "")) for e in el]
    nms = [names(e) for e in el]
    n = len(docs)
    avg = sum(len(x) for x in docs) / max(n, 1)
    df = Counter()
    for x in docs:
        for t in set(x):
            df[t] += 1
    city_q = bool(CITY.search(ql))
    scores = {}
    matched = {}
    for e, doc, nt in zip(el, docs, nms):
        tf = Counter(doc)
        s = 0.0
        m = set()
        ds = set(doc)
        ns = set(nt)
        for t in qset:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * (tf[t] * 2.5) / (tf[t] + 1.5 * (0.25 + 0.75 * len(doc) / avg))
                m.add(t)
            else:
                for c in ds:
                    if sim(t, c) > 0:
                        m.add(t)
                        break
            best = 0.0
            for x in ns:
                v = sim(t, x)
                if v > best:
                    best = v
            if best > 0:
                s += NAME_W * best
                m.add(t)
        if city_q and proper(e.get("content", "")):
            s += CITY_BONUS
        scores[e["id"]] = s
        matched[e["id"]] = m
    tdf = {t: sum(1 for e in el if t in matched[e["id"]]) for t in qset}
    able = {t for t in qset if tdf[t] >= 1}
    if not able:
        if not city_q:
            return []
        cand = [e for e in el if proper(e.get("content", ""))]
        if not cand:
            return []
        cand.sort(key=lambda e: (-scores[e["id"]], -e.get("sequence", 0), e["id"]))
        return [cand[0]["id"]]
    low = min(tdf[t] for t in able)
    tier = {t for t in able if tdf[t] == low}
    top = sorted(el, key=lambda e: (-scores[e["id"]], -e.get("sequence", 0), e["id"]))
    first = top[0]
    if scores[first["id"]] < THRESH:
        return []
    if not (matched[first["id"]] & tier) and not (city_q and proper(first.get("content", ""))):
        return []
    return [e["id"] for e in top[:10]]


def main(argv):
    if len(argv) >= 3:
        inp, outp = argv[1], argv[2]
    elif len(argv) == 2:
        inp = argv[1]
        outp = os.path.join("/output", os.path.basename(inp)[:-3] + ".out")
    else:
        names_in = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        inp = os.path.join("/input", names_in[0])
        outp = os.path.join("/output", names_in[0][:-3] + ".out")
    try:
        with open(inp, encoding="utf-8") as f:
            data = json.load(f)
        ans = retrieve(data)
    except Exception:
        ans = []
    d = os.path.dirname(outp)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(json.dumps(ans))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
