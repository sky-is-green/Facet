#!/usr/bin/env python3
"""Build D3 Strata strong-gate summary (raw + audited/cap-extended where available)
and paired comparisons against the frozen quality/small references."""
from __future__ import annotations

import glob
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/penis/Desktop/work/facet-capability")
RAW = ROOT / "strata-D3/results/raw"
CAPS = ROOT / "strata-D3/results/caps"
RES = ROOT / "strata-D3/results"
REF = Path("/home/penis/Desktop/work/facet-finish/strong-gate")
FINAL = REF / "results/quality-audit/final-corrected-summary.json"
FACET = Path("/home/penis/Desktop/qwen4-35b/facet-repo")
sys.path.insert(0, str(FACET / "eval/graders"))

# D3 manual salvage audit: final answer correct in prose but missed by the frozen extractor
D3_SALVAGE = {
    "math500-100-32k-xhigh.jsonl": {
        "math500:test/algebra/109.json": "prose b=0; trailing sentence extracted",
        "math500:test/algebra/2253.json": "9 & 2 = 3sqrt3/4; operator confused parser",
        "math500:test/algebra/2743.json": "pencil costs 29; trailing check extracted",
        "math500:test/counting_and_probability/666.json": "225 different battalions; markdown wrapper",
        "math500:test/intermediate_algebra/690.json": "(1,-16,-4,43); trailing check extracted",
        "math500:test/number_theory/342.json": "54 mod 6 = 0; trailing prose extracted",
        "math500:test/number_theory/914.json": "9 elements; markdown wrapper",
        "math500:test/prealgebra/1743.json": "3; trailing parenthetical extracted",
        "math500:test/prealgebra/2019.json": "4.5; trailing check extracted",
        "math500:test/prealgebra/65.json": "6; trailing check extracted",
        "math500:test/precalculus/452.json": "(E); markdown wrapper",
        "math500:test/precalculus/695.json": "boxed y<=0, i.e. range (-inf,0]",
    },
    "reasoning100-64k-xhigh.jsonl": {
        "reasoning:hmmt2024:9": "boxed set {0, i sqrt6, -i sqrt6}; math_verify set mismatch",
        "reasoning:hmmt2024:27": "prose perimeter 8 sqrt11; extractor took an equation",
        "reasoning:hmmt2024:18": "exact 4^2024/C(4048,2024)-2 in Answer; extractor took trailing approx",
        "reasoning:hmmt2025:20": "448/3 in Answer; extractor took trailing check prose",
        "reasoning:hmmt2025:25": "XP = sqrt23 - 2 sqrt3; extractor took earlier PY=2sqrt3",
    },
}


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def text_metrics(t):
    t = t or ""
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    c = Counter(lines)
    top_line = (c.most_common(1)[0][1] / len(lines)) if lines else 0
    unique_line = (len(c) / len(lines)) if lines else 1.0
    words = re.findall(r"\S+", t)
    ng = [tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
    rep8 = (1 - len(set(ng)) / len(ng)) if ng else 0
    return {"chars": len(t), "lines": len(lines), "unique_line": round(unique_line, 3),
            "top_line": round(top_line, 3), "rep8": round(rep8, 3)}


def reason_task(fn):
    rows = load(RAW / fn)
    if not rows:
        return None
    salvage_map = D3_SALVAGE.get(fn, {})
    caps = [r for r in rows if r.get("finish_reason") == "length"]
    raw_correct = set()
    noncap_correct = set()
    noncap_salvage = set()
    noncap_wrong = set()
    for r in rows:
        i = r["id"]
        ok = bool((r.get("grade") or {}).get("correct"))
        if ok:
            raw_correct.add(i)
        if r.get("finish_reason") == "length":
            continue
        if ok:
            noncap_correct.add(i)
        elif i in salvage_map:
            noncap_salvage.add(i)
        else:
            noncap_wrong.add(i)
    # optional cap-continuation output
    cap_file = CAPS / f"cont-{fn}"
    cont = {r["id"]: r for r in load(cap_file) if "error" not in r}
    cap_ids = {r["id"] for r in caps}
    cap_solved, cap_wrong, cap_still = set(), set(), set()
    for cid in cap_ids:
        rr = cont.get(cid)
        if rr is None or rr.get("finish_reason") == "length":
            cap_still.add(cid)
            continue
        # grader applied later if not present
        g = rr.get("grade")
        if g and g.get("correct"):
            cap_solved.add(cid)
        else:
            cap_wrong.add(cid)
    status = {}
    for r in rows:
        i = r["id"]
        if i in cap_ids:
            status[i] = "solved_cap" if i in cap_solved else ("wrong_cap" if i in cap_wrong else "still_cap")
        else:
            status[i] = "correct" if (i in noncap_correct or i in noncap_salvage) else "wrong"
    return {
        "n": len(rows), "raw_correct": len(raw_correct), "salvage": len(noncap_salvage),
        "base_corrected": len(noncap_correct), "noncap_correct": len(noncap_correct),
        "noncap_salvage": len(noncap_salvage), "caps_initial": len(cap_ids),
        "caps_attempted": len(cap_ids & set(cont)), "cap_solved": len(cap_solved),
        "cap_wrong": len(cap_wrong), "cap_still": len(cap_still),
        "effective_correct": len(noncap_correct) + len(noncap_salvage) + len(cap_solved),
        "genuine_noncap_wrong": len(noncap_wrong),
        "raw_caps": len(caps),
        "_status": status,
        "_raw_correct": sorted(raw_correct),
        "_salvage_ids": sorted(noncap_salvage),
        "_wrong_ids": sorted(noncap_wrong),
    }


def tools_task():
    rows = load(RAW / "tools100.jsonl")
    if not rows:
        return None
    items = {it["id"]: it for it in load(FACET / "eval/qwen4-hard-v1/tools.jsonl")}
    import tool_envs
    from tool_envs import TableEnv
    orig = TableEnv._match
    aliases = {"==": "=", "eq": "=", "equals": "=", "is": "=", "≠": "!=", "ne": "!=",
               "gt": ">", "gte": ">=", "ge": ">=", "lt": "<", "lte": "<=", "le": "<="}

    def patched(self, r, col, op, val):
        return orig(self, r, col, aliases.get(str(op).strip().lower(), op), val)

    TableEnv._match = patched
    try:
        state_ok = {}
        for r in rows:
            if r["id"].startswith("tools:tabular"):
                it = items[r["id"]]
                env = tool_envs.make_env(it["env"], it["init"])
                err = None
                for c in r.get("calls") or []:
                    try:
                        env.call(c["name"], c.get("args") or {})
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"
                        break
                state_ok[r["id"]] = bool(err is None and env.check(it["expected"]))
            else:
                state_ok[r["id"]] = bool((r.get("grade") or {}).get("correct"))
    finally:
        TableEnv._match = orig
    strict = sum(bool((r.get("grade") or {}).get("correct")) for r in rows)
    return {"n": len(rows), "strict_correct": strict,
            "state_correct_diagnostic": sum(1 for v in state_ok.values() if v),
            "_status": {r["id"]: ("correct" if (r.get("grade") or {}).get("correct") else "wrong") for r in rows},
            "_state_ok": state_ok}


def ifeval_task():
    sp = sorted(glob.glob(str(RAW / "lm-eval-ifeval/facet/samples_ifeval_*.jsonl")))
    if not sp:
        return None
    rows = load(sp[-1])
    raw = {f"ifeval:{r['doc_id']}": (bool(r["prompt_level_strict_acc"]),
                                     bool(r["prompt_level_loose_acc"])) for r in rows}
    capf = CAPS / "ifeval-caps-4096.jsonl"
    caps = {r["id"]: r for r in load(capf) if "error" not in r}
    raw_s = sum(v[0] for v in raw.values())
    raw_l = sum(v[1] for v in raw.values())
    eff_s, eff_l = raw_s, raw_l
    status = {}
    solved_s = solved_l = lost_s = lost_l = still = 0
    for i, (s, l) in raw.items():
        if i in caps:
            rr = caps[i]
            if rr.get("finish_reason") == "length" and rr.get("grade") is None:
                still += 1
                status[i] = "still_cap"
                continue
            g = rr.get("grade") or {}
            gs = bool(g.get("prompt_level_strict_acc"))
            gl = bool(g.get("prompt_level_loose_acc"))
            eff_s += int(gs) - int(s)
            eff_l += int(gl) - int(l)
            solved_s += int(gs and not s)
            solved_l += int(gl and not l)
            lost_s += int((not gs) and s)
            lost_l += int((not gl) and l)
            status[i] = "strict" if gs else ("loose" if gl else "fail")
        else:
            status[i] = "strict" if s else ("loose" if l else "fail")
    return {"n": len(raw), "raw_strict": raw_s, "raw_loose": raw_l,
            "caps_rerun": len(caps), "cap_solved_strict": solved_s, "cap_solved_loose": solved_l,
            "cap_lost_strict": lost_s, "cap_lost_loose": lost_l, "cap_still": still,
            "effective_strict": eff_s, "effective_loose": eff_l,
            "strict_pct": round(100 * eff_s / len(raw), 2), "loose_pct": round(100 * eff_l / len(raw), 2),
            "_status": status}


def vision_task():
    rows = load(RAW / "vision150-f16.jsonl")
    if not rows:
        return None
    raw = {r["id"]: r for r in rows}
    capf = CAPS / "vision-caps-4096.jsonl"
    caps = {r["id"]: r for r in load(capf) if "error" not in r}
    cap_ids = {i for i, r in raw.items() if r.get("finish_reason") == "length"}
    eff = sum(bool((r.get("grade") or {}).get("correct")) for r in raw.values())
    solved = wrong = still = 0
    status = {}
    for i, r in raw.items():
        baseok = bool((r.get("grade") or {}).get("correct"))
        if i in cap_ids:
            rr = caps.get(i)
            if rr is None:
                still += 1
                status[i] = "still_cap"
                continue
            ok = bool((rr.get("grade") or {}).get("correct"))
            if ok:
                solved += 1
                status[i] = "solved_cap"
            elif rr.get("finish_reason") == "length":
                still += 1
                status[i] = "still_cap"
            else:
                wrong += 1
                status[i] = "wrong_cap"
            eff += int(ok) - int(baseok)
        else:
            status[i] = "correct" if baseok else "wrong"
    return {"n": len(raw), "raw_correct": sum(bool((r.get("grade") or {}).get("correct")) for r in raw.values()),
            "caps_initial": len(cap_ids), "caps_rerun": len(caps), "cap_solved": solved,
            "cap_wrong": wrong, "cap_still": still, "effective_correct": eff,
            "effective_wrong": len(raw) - eff - still, "still_capped": still, "_status": status}


def coding_task():
    rows = load(RAW / "coding25-32k-high.jsonl")
    if not rows:
        return None
    cap_ids = {r["id"] for r in rows if r.get("finish_reason") == "length"}
    cont = {r["id"]: r for r in load(CAPS / "cont-coding25-32k-high.jsonl") if "error" not in r}
    frozen = sum(bool((r.get("grade") or {}).get("correct")) for r in rows)
    audit_path = CAPS / "coding25-language-aware.jsonl"
    audit = {r["id"]: r for r in load(audit_path)} if audit_path.exists() else {}
    diag_rows = sum(1 for r in rows if audit.get(r["id"], {}).get("diagnostic_correct"))
    status = {}
    for r in rows:
        i = r["id"]
        if i in cap_ids:
            rr = cont.get(i)
            if rr is None or (rr.get("finish_reason") == "length" and not (rr.get("content") or "").strip()):
                status[i] = "still_cap"
            elif rr.get("grade") and rr["grade"].get("correct"):
                status[i] = "solved_cap"
            else:
                status[i] = "wrong_cap"
        else:
            status[i] = "correct" if (r.get("grade") or {}).get("correct") else "wrong"
    return {"n": len(rows), "raw_frozen_correct": frozen, "language_aware_diagnostic": diag_rows,
            "caps_initial": len(cap_ids), "caps_attempted": len(set(cont) & cap_ids),
            "_status": status}


def ppl_task():
    out = {}
    names = {"wikitext2-test": "wikitext2-test", "c4-val": "c4-val",
             "gsm8k-train": "gsm8k-train", "code-eval": "code-eval"}
    for name in names:
        p = RES / "ppl" / f"summary-D3-strata-{name}.json"
        if p.exists():
            d = json.load(open(p))
            out[name] = {"ppl": d["ppl"], "n": d["n"], "chunks": d["chunks_done"]}
    return out or None


def choice_task():
    out = {}
    for name in ("hs", "wg"):
        p = RES / "choice" / f"{name}1000-summary.json"
        if p.exists():
            out[name] = json.load(open(p))
    return out or None


def okay_ref(st):
    return st in ("correct", "solved_cap", "strict", "loose")


def main():
    ref = json.load(open(FINAL))
    arms = {}
    for fn in ["aime30-32k-xhigh.jsonl", "math500-100-32k-xhigh.jsonl",
               "gpqa-diamond-32k-xhigh.jsonl", "reasoning100-64k-xhigh.jsonl"]:
        arms[fn] = reason_task(fn)
    arms["tools100"] = tools_task()
    arms["ifeval"] = ifeval_task()
    arms["vision150"] = vision_task()
    arms["coding25"] = coding_task()
    out = {"arms": {"D3-strata": arms}, "paired": {}, "ppl": ppl_task(), "choice": choice_task()}

    def status_map(arm_obj, task):
        if task == "coding25":
            return arm_obj.get(task, {}).get("_status", {}) if arm_obj.get(task) else {}
        return arm_obj.get(task, {}).get("_status", {}) if arm_obj.get(task) else {}

    print("=== D3 Strata raw/audited summary ===")
    for k, v in arms.items():
        if v is None:
            print(k, None)
            continue
        print(k, {kk: vv for kk, vv in v.items() if not kk.startswith("_")})

    # paired vs quality & small effective status
    for task in ["aime30-32k-xhigh.jsonl", "math500-100-32k-xhigh.jsonl",
                 "gpqa-diamond-32k-xhigh.jsonl", "reasoning100-64k-xhigh.jsonl",
                 "tools100", "vision150"]:
        if not arms.get(task):
            continue
        dm = arms[task]["_status"]
        for arm in ["quality", "small"]:
            ref_arm = ref["arms"][arm].get(task)
            if not ref_arm:
                continue
            rm = ref_arm.get("_status", {})
            for label, fn in [("raw", lambda s: s in ("correct", "strict", "loose")),
                              ("effective", lambda s: s in ("correct", "solved_cap", "strict", "loose"))]:
                ids = set(dm) & set(rm)
                d3only = sum(1 for i in ids if fn(dm[i]) and not fn(rm[i]))
                refonly = sum(1 for i in ids if fn(rm[i]) and not fn(dm[i]))
                n = d3only + refonly
                p = binom_two_sided(min(d3only, refonly), n)
                key = f"{task}: D3 vs {arm} [{label}]"
                out["paired"][key] = {"d3_only": d3only, "ref_only": refonly, "n": len(ids),
                                      "diff_pt": round(100 * (d3only - refonly) / len(ids), 2),
                                      "p": round(p, 4)}
    if arms.get("ifeval"):
        dm = arms["ifeval"]["_status"]
        for arm in ["quality", "small"]:
            rm = ref["arms"][arm]["ifeval"]["_status"]
            for label in ["strict", "loose"]:
                ids = set(dm) & set(rm)
                ok = (lambda s: s == "strict") if label == "strict" else (lambda s: s in ("strict", "loose"))
                d3only = sum(1 for i in ids if ok(dm[i]) and not ok(rm[i]))
                refonly = sum(1 for i in ids if ok(rm[i]) and not ok(dm[i]))
                n = d3only + refonly
                out["paired"][f"ifeval: D3 vs {arm} [{label}]"] = {
                    "d3_only": d3only, "ref_only": refonly, "n": len(ids),
                    "diff_pt": round(100 * (d3only - refonly) / len(ids), 2),
                    "p": round(binom_two_sided(min(d3only, refonly), n), 4)}
    print("\n=== paired ===")
    for k, v in out["paired"].items():
        print(k, v)
    print("\nPPL:", out["ppl"])
    print("CHOICE:", out["choice"])
    (RES / "summary-D3-strata.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", RES / "summary-D3-strata.json")


if __name__ == "__main__":
    main()
