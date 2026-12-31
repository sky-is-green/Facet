#!/usr/bin/env python3
"""Score frozen HellaSwag-1000 / WinoGrande-1000 on Strata via teacher-forced
STRATA_LOGPOS rows from a resident --serve engine.

Tokenization and scoring replicate Loom's llama-perplexity implementation:
  HS: task order = std::mt19937(1) selection over the 10042-task file;
      score = mean log-prob of tokens from common_prefix onward for
      tokenize(context + " " + ending); argmax of the 4 scores vs gold.
  WG: task order = mt19937(1) scale/swap selection over the 1267-task CSV;
      tokenize(first+choice+second), replicate skip_choice trimming and
      mean log-prob; score_1st > score_2nd -> 1 else 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path("/home/penis/Desktop/work/facet-capability/strata-small-d1/prep/choice")
CORPUS = pathlib.Path("/home/penis/Desktop/work/facet-finish/eval/corpus")
GGUF = "/home/penis/Desktop/work/facet-capability/strata-small-d1/prep/small-d1-trunk40.gguf"
CFG = "/home/penis/Desktop/work/facet-capability/strata-small-d1/config-small-d1-choice.json"


def load_tokenizer():
    sys.path.insert(0, "/home/penis/Desktop/work/strata/terminal/tools")
    import strata_tokenizer as ST
    return ST.Tokenizer.from_gguf(GGUF)


def parse_wg_lines(text: str):
    out = []
    for line in text.split("\n"):
        if line == "":
            continue
        cp = [0] * 4
        ipos = 0
        quote_open = False
        for i, ch in enumerate(line):
            if not quote_open:
                if ch == ",":
                    cp[ipos] = i
                    ipos += 1
                    if ipos == 4:
                        break
                elif ch == '"':
                    quote_open = True
            else:
                if ch == '"':
                    quote_open = False
        if ipos != 4:
            print("WARN no commas", line[:80], file=sys.stderr)
            continue
        sentence = (line[cp[0] + 2:cp[1] - 1] if line[cp[0] + 1] == '"'
                    else line[cp[0] + 1:cp[1]])
        choice1 = line[cp[1] + 1:cp[2]]
        choice2 = line[cp[2] + 1:cp[3]]
        answer = line[cp[3] + 1:]
        where = sentence.find("_")
        if where < 0:
            print("WARN no _", line[:80], file=sys.stderr)
            continue
        first = sentence[:where]
        second = sentence[where + 1:]
        try:
            ans = int(answer.strip())
        except Exception:
            print("WARN bad answer", answer, file=sys.stderr)
            continue
        if ans not in (1, 2):
            continue
        out.append({"first": first, "second": second, "choices": [choice1, choice2], "answer": ans})
    return out


class Engine:
    def __init__(self, cfg_path, tsv_path, log_path):
        cfg = json.load(open(cfg_path))
        env = dict(os.environ)
        env.update(cfg.get("env") or {})
        env["HIP_VISIBLE_DEVICES"] = "1"
        env["LD_LIBRARY_PATH"] = "/opt/rocm/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["STRATA_LOGPOS"] = str(tsv_path)
        env["STRATA_LOGPOS_TOPK"] = "0"
        env.pop("STRATA_LOGPOS_EXTRA", None)
        if pathlib.Path(tsv_path).exists():
            pathlib.Path(tsv_path).unlink()
        self.errf = open(log_path, "w")
        self.tsv = pathlib.Path(tsv_path)
        self.pos = 0
        argv = [cfg["exe"], "--serve", *cfg["args"]]
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errf,
                                  text=True, cwd=cfg.get("cwd"), env=env, bufsize=1)
        for line in self.p.stdout:
            if line.startswith("READY"):
                return
        raise RuntimeError(f"engine ended before READY; see {log_path}")

    def rows_for(self, ids):
        self.p.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        done = None
        for line in self.p.stdout:
            if line.startswith(("DONE", "ERR")):
                done = line.strip()
                break
        if done is None or not done.startswith("DONE"):
            raise RuntimeError(f"engine answered {done!r}")
        rows = {}
        if self.tsv.exists():
            with self.tsv.open("rb") as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
            for ln in data.decode().splitlines():
                parts = ln.split("\t")
                if len(parts) < 8:
                    continue
                pos = int(parts[0]); tgt = int(parts[1]); logp = float(parts[2])
                rows[pos] = (tgt, logp)
        # validate targets where they correspond to ids[pos+1]
        for pos, (tgt, logp) in rows.items():
            if 0 <= pos < len(ids) - 1 and tgt != ids[pos + 1]:
                raise RuntimeError(f"pos {pos} target {tgt} != ids[{pos+1}] {ids[pos+1]} (len {len(ids)})")
        return rows

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass
        self.errf.close()


def score_seq(eng: Engine, ids, start_tok: int, end_last: bool, last: int):
    """Mean logp over rows pos = start_tok-1 .. len(ids)-2-last.
    This is tokens start_tok .. len(ids)-1-last, matching Loom's loops.
    start_tok = n_base; divisor = len(ids) - n_base - last."""
    rows = eng.rows_for(ids)
    count = len(ids) - start_tok - last
    if count <= 0:
        raise RuntimeError(f"bad count {count} ids={len(ids)} start={start_tok} last={last}")
    total = 0.0
    for j in range(start_tok - 1, len(ids) - 1 - last):
        if j not in rows:
            raise RuntimeError(f"missing row pos {j} (len {len(ids)}, start {start_tok}, last {last}, rows {len(rows)})")
        total += rows[j][1]
    return total / count


def run_hs(eng, tok, outdir, limit=0):
    lines = (CORPUS / "hellaswag_val_full.txt").read_text().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    selected = [int(x) for x in (HERE / "hs-selected.txt").read_text().splitlines() if x.strip()]
    if limit:
        selected = selected[:limit]
    out_jsonl = outdir / "hs1000-tasks.jsonl"
    log_out = outdir / "hs1000-small-d1-strata.log"
    done = {}
    if out_jsonl.exists():
        for ln in out_jsonl.open():
            r = json.loads(ln)
            done[r["index"]] = r
    n_correct = sum(1 for k in done if done[k]["correct"])
    with out_jsonl.open("a") as jf, log_out.open("w") as lf:
        for i, idx in enumerate(selected):
            if i in done:
                r = done[i]
            else:
                ctx = lines[idx * 6]
                gold = int(lines[idx * 6 + 1])
                endings = [lines[idx * 6 + 2 + j] for j in range(4)]
                toks = [tok.encode(ctx + " " + e, parse_special=False) for e in endings]
                cp = 0
                while cp < len(toks[0]) and all(len(t) > cp and t[cp] == toks[0][cp] for t in toks):
                    cp += 1
                scores = []
                for j in range(4):
                    seq = toks[j]
                    # Loom HS: first token at common_prefix + rest, average len(seq)-cp
                    rows = eng.rows_for(seq)
                    total = 0.0
                    for jj in range(cp - 1, len(seq) - 1):
                        if jj not in rows:
                            raise RuntimeError(f"HS idx {idx} ending {j}: missing row {jj} len {len(seq)} cp {cp} rows {len(rows)}")
                        total += rows[jj][1]
                    scores.append(total / (len(seq) - cp))
                best = 0
                for j in range(1, 4):
                    if scores[j] > scores[best]:
                        best = j
                correct = (best == gold)
                r = {"index": i, "raw_task": idx, "gold": gold, "best": best,
                     "correct": bool(correct), "scores": scores,
                     "lens": [len(t) for t in toks], "common_prefix": cp,
                     "tokens": toks, "context": ctx, "endings": endings}
                jf.write(json.dumps(r, ensure_ascii=False) + "\n")
                jf.flush()
                done[i] = r
                n_correct += int(correct)
                if (i + 1) % 10 == 0 or i < 3:
                    print(f"[HS] {i+1}/{len(selected)} acc={100*n_correct/(i+1):.2f}% raw={idx} cp={cp} lens={[len(t) for t in toks]} best={best} gold={gold}", flush=True)
            lf.write(f"{i+1}\t{100*n_correct/(i+1):.8f}%\n")
            lf.flush()
    summary = {"task": "hellaswag1000", "n": len(selected), "correct": n_correct,
               "accuracy": n_correct / len(selected)}
    (outdir / "hs1000-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("HS SUMMARY", summary, flush=True)
    return summary


def run_wg(eng, tok, outdir, limit=0):
    data = parse_wg_lines((CORPUS / "winogrande-debiased-eval.csv").read_text())
    if len(data) != 1267:
        print(f"WARN parsed {len(data)} WG tasks (expected 1267)", flush=True)
    selected = [int(x) for x in (HERE / "wg-selected.txt").read_text().splitlines() if x.strip()]
    if limit:
        selected = selected[:limit]
    out_jsonl = outdir / "wg1000-tasks.jsonl"
    log_out = outdir / "wg1000-small-d1-strata.log"
    done = {}
    if out_jsonl.exists():
        for ln in out_jsonl.open():
            r = json.loads(ln)
            done[r["index"]] = r
    n_correct = sum(1 for k in done if done[k]["correct"])
    with out_jsonl.open("a") as jf, log_out.open("w") as lf:
        for i, idx in enumerate(selected):
            if i in done:
                r = done[i]
            else:
                t = data[idx]
                seqs = [tok.encode(t["first"] + t["choices"][s] + t["second"], parse_special=False) for s in (0, 1)]
                nb = [len(tok.encode(t["first"] + t["choices"][s], parse_special=False)) for s in (0, 1)]
                cp = 0
                while cp < len(seqs[0]) and cp < len(seqs[1]) and seqs[0][cp] == seqs[1][cp]:
                    cp += 1
                skip_choice = (len(seqs[0]) - cp > 3 and len(seqs[1]) - cp > 3)
                nbase = [nb[s] if skip_choice else cp for s in (0, 1)]
                last = [1 if len(seqs[s]) - nbase[s] > 1 else 0 for s in (0, 1)]
                scores = [score_seq(eng, seqs[s], nbase[s], True, last[s]) for s in (0, 1)]
                result = 1 if scores[0] > scores[1] else 2
                correct = (result == t["answer"])
                r = {"index": i, "raw_task": idx, "answer": t["answer"], "result": result,
                     "correct": bool(correct), "scores": scores, "skip_choice": skip_choice,
                     "common_prefix": cp, "n_base": nb, "last": last,
                     "tokens": seqs, "first": t["first"], "second": t["second"],
                     "choices": t["choices"]}
                jf.write(json.dumps(r, ensure_ascii=False) + "\n")
                jf.flush()
                done[i] = r
                n_correct += int(correct)
                if (i + 1) % 25 == 0 or i < 3:
                    print(f"[WG] {i+1}/{len(selected)} acc={100*n_correct/(i+1):.2f}% raw={idx} result={result} gold={t['answer']} skip={skip_choice} scores={scores}", flush=True)
            lf.write(f"{i+1}\t{100*n_correct/(i+1):.4f}\t{0:.6f}  {0:.6f}  {r['result']}  {r['answer']}\n")
            lf.flush()
    summary = {"task": "winogrande1000", "n": len(selected), "correct": n_correct,
               "accuracy": n_correct / len(selected)}
    (outdir / "wg1000-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("WG SUMMARY", summary, flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["hs", "wg", "both"], required=True)
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--out", default="/home/penis/Desktop/work/facet-capability/strata-small-d1/results/choice")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    outdir = pathlib.Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    tag = args.task + (f"-lim{args.limit}" if args.limit else "")
    eng = Engine(args.config, outdir / f"logpos-{tag}.tsv", outdir / f"engine-{tag}.log")
    try:
        t0 = time.time()
        if args.task in ("hs", "both"):
            run_hs(eng, tok, outdir, args.limit)
        if args.task in ("wg", "both"):
            run_wg(eng, tok, outdir, args.limit)
        print(f"done in {time.time()-t0:.1f}s", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
