#!/usr/bin/env python3
"""Build the 175-item quality-plus failure-flip dataset + behavioral/termination proxies."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer

ROOT = Path('/home/penis/Desktop/work/facet-finish')
CAL = ROOT / 'calibration/proxy'
SG = ROOT / 'strong-gate'
sys.path.insert(0, str(SG))
import analyze_reruns  # noqa: E402 (coding evaluator only; no grading threads)

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def load_json(p):
    return json.load(open(p))

def text_metrics(t):
    t = t or ''
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    c = Counter(lines)
    top_line = (c.most_common(1)[0][1] / len(lines)) if lines else 0.0
    unique_line = (len(c) / len(lines)) if lines else 1.0
    words = re.findall(r'\S+', t)
    ng = [tuple(words[i:i+8]) for i in range(max(0, len(words) - 7))]
    rep8 = (1 - len(set(ng)) / len(ng)) if ng else 0.0
    return {'chars': len(t), 'lines': len(lines), 'unique_line': round(unique_line, 4),
            'top_line': round(top_line, 4), 'rep8': round(rep8, 4)}

def main():
    tok = AutoTokenizer.from_pretrained('/home/penis/Desktop/work/bench-2026-12/tokenizer-qwen4')
    markers = load_json(SG / 'overthinking/markers-qwen4.json')
    marker_ids = {int(x['id']) for x in markers['single_token_markers']}
    print('marker ids', len(marker_ids))

    rows = []

    def features(domain, item_id, text, usage, finish_reason, cap_override=None, extra=None):
        ids = tok(text or '', add_special_tokens=False).input_ids
        mcount = sum(1 for i in ids if i in marker_ids)
        mt = text_metrics(text or '')
        comp_tok = (usage or {}).get('completion_tokens')
        nt = len(ids)
        cap = int(finish_reason == 'length') if cap_override is None else int(cap_override)
        rec = {
            'id': item_id, 'domain': domain,
            'completion_tokens': comp_tok,
            'text_tokens': nt,
            'cap': cap,
            'marker_count': mcount,
            'marker_rate_per_1k': round(1000.0 * mcount / max(1, nt), 4),
            'marker_rate_comp_per_1k': round(1000.0 * mcount / max(1, comp_tok or nt), 4),
            **mt,
        }
        if extra:
            rec.update(extra)
        return rec

    # ---- IFEval: 95 strict-failed items rerun at 4096 in quality-plus ----
    samples = load(SG / 'results/quality/lm-eval-ifeval/facet/samples_ifeval_2026-12-23T23-33-47.935897.jsonl')
    sample_by_doc = {s['doc_id']: s for s in samples}
    if_items = {x['id']: x for x in load(SG / 'items/quality-plus-fail/ifeval-fails.jsonl')}
    for r in load(SG / 'results/quality-plus-fail/ifeval-fails-4096.jsonl'):
        if r.get('error'):
            continue
        it = if_items[r['id']]
        s = sample_by_doc[it['doc_id']]
        resp = s['filtered_resps'][0]
        if isinstance(resp, list):
            resp = resp[0]
        old_tokens = r.get('old_tokens')
        cap = 1 if (old_tokens is not None and old_tokens >= 1024) else 0
        rec = features('ifeval', r['id'], resp,
                       {'completion_tokens': old_tokens}, None, cap_override=cap,
                       extra={'old_tokens': old_tokens,
                              'quality_strict': bool(r.get('old_strict')),
                              'quality_loose': bool(r.get('old_loose'))})
        rec['y_strict'] = int(bool(r['grade']['prompt_level_strict_acc']))
        rec['y_loose'] = int(bool(r['grade']['prompt_level_loose_acc']))
        rec['plus_finish'] = r.get('finish_reason')
        rows.append(rec)

    # ---- Vision: 8 quality failures rerun at 4096 ----
    qv = {x['id']: x for x in load(SG / 'results/quality/vision150-f16.jsonl')}
    vitems = {x['id']: x for x in load(SG / 'items/quality-plus-fail/vision-fails.jsonl')}
    for r in load(SG / 'results/quality-plus-fail/vision-fails-4096.jsonl'):
        if r.get('error'):
            continue
        q = qv[r['id']]
        txt = (q.get('reasoning') or '') + '\n' + (q.get('answer') or '')
        rec = features('vision', r['id'], txt, q.get('usage'), q.get('finish_reason'),
                       extra={'subset': q.get('subset'), 'plus_finish': r.get('finish_reason')})
        rec['y_strict'] = int(bool(r['grade']['correct']))
        rec['y_loose'] = rec['y_strict']
        rows.append(rec)

    # ---- Tools: 41 quality failures ----
    qt = {x['id']: x for x in load(SG / 'results/quality/tools100.jsonl')}
    for r in load(SG / 'results/quality-plus-fail/tools-fails.jsonl'):
        if r.get('error'):
            continue
        q = qt[r['id']]
        txt = (q.get('reasoning') or '') + '\n' + (q.get('content') or '')
        rec = features('tools', r['id'], txt, q.get('usage'), q.get('finish_reason'),
                       extra={'turns': q.get('turns'), 'calls': len(q.get('calls') or []),
                              'plus_finish': r.get('finish_reason')})
        rec['y_strict'] = int(bool((r.get('grade') or {}).get('correct')))
        rec['y_loose'] = rec['y_strict']
        rows.append(rec)

    # ---- Coding: 15 diagnostic failures; language-aware grading ----
    qc = {x['id']: x for x in load(SG / 'results/quality/coding25-32k-high.jsonl')}
    citems = {x['id']: x for x in load(SG / 'items/quality-plus-fail/coding25-fails.jsonl')}
    for r in load(SG / 'results/quality-plus-fail/coding25-fails-32k-high.jsonl'):
        if r.get('error'):
            continue
        q = qc[r['id']]
        txt = (q.get('reasoning') or '') + '\n' + (q.get('content') or '')
        rec = features('coding', r['id'], txt, q.get('usage'), q.get('finish_reason'),
                       extra={'plus_finish': r.get('finish_reason')})
        ok, why = analyze_reruns.evaluate_code(citems[r['id']], r.get('content') or '')
        rec['y_strict'] = int(bool(ok))
        rec['y_loose'] = rec['y_strict']
        rec['plus_detail'] = why
        rows.append(rec)

    # ---- AIME+GPQA: 16/44 completed at 64K; status in summary json ----
    summary = load_json(SG / 'results/quality-plus-fail/quality-plus-fail-summary.json')
    status = {x['id']: x['status'] for x in summary['aime-gpqa']}
    qa = {x['id']: x for x in load(SG / 'results/quality/aime30-32k-xhigh.jsonl')}
    qg = {x['id']: x for x in load(SG / 'results/quality/gpqa-diamond-32k-xhigh.jsonl')}
    for r in load(SG / 'results/quality-plus-fail/aime-gpqa-fails-64k-xhigh.jsonl'):
        if r.get('error'):
            continue
        q = qa.get(r['id']) or qg.get(r['id'])
        if q is None:
            print('missing baseline row', r['id']); continue
        txt = (q.get('reasoning') or '') + '\n' + (q.get('content') or '')
        dom = 'aime' if r['id'].startswith('reasoning:') else 'gpqa'
        st = status.get(r['id'])
        rec = features('aime_gpqa', r['id'], txt, q.get('usage'), q.get('finish_reason'),
                       extra={'subtask': dom, 'plus_status': st, 'plus_finish': r.get('finish_reason')})
        rec['y_strict'] = int(st == 'SOLVED')
        rec['y_loose'] = rec['y_strict']
        rows.append(rec)

    # save
    out = CAL / 'labels.jsonl'
    out.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n')
    by_dom = Counter(r['domain'] for r in rows)
    pos_by_dom = Counter(r['domain'] for r in rows if r['y_strict'])
    print('total', len(rows), 'positive', sum(r['y_strict'] for r in rows))
    print('by domain', dict(by_dom))
    print('pos by domain', dict(pos_by_dom))
    print('wrote', out)

if __name__ == '__main__':
    main()
