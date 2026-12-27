#!/usr/bin/env python3
"""Rerun the 18 IFEval responses that hit the 1024-token cap in the quality run
at max_tokens 4096, same temperature=0 / chat template / no thinking, then
grade with lm-eval's IFEval process_results. Diagnostic; frozen files untouched."""
from __future__ import annotations
import argparse, json, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lm_eval.tasks.ifeval.utils import process_results

def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--items', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--concurrency', type=int, default=2)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--logit-bias-file', default=None)
    ap.add_argument('--timeout', type=float, default=1800)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.items) if l.strip()]
    logit_bias = json.load(open(args.logit_bias_file)) if args.logit_bias_file else None
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('')
    lock = threading.Lock(); t0 = time.time(); done = 0
    def one(it):
        body = {'model':'qwen4','messages':it['messages'],
                'max_tokens':args.max_tokens,'temperature':0.0,'stream':False}
        if logit_bias is not None:
            body['logit_bias'] = logit_bias
        st=time.time()
        try:
            d=post(args.url,body,args.timeout)
            msg=d['choices'][0]['message']; resp=msg.get('content') or ''
            grade=process_results(it['doc'],[resp])
            return {'id':it['id'],'doc_id':it['doc_id'],'response':resp,
                    'finish_reason':d['choices'][0].get('finish_reason'),
                    'usage':d.get('usage',{}),'wall_s':time.time()-st,
                    'grade':grade,'old_tokens':it.get('old_tokens'),
                    'old_strict':it.get('old_strict'),'old_loose':it.get('old_loose')}
        except Exception as e:
            return {'id':it['id'],'doc_id':it['doc_id'],'error':f'{type(e).__name__}: {e}'}
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs=[ex.submit(one,it) for it in rows]
        for fut in as_completed(futs):
            rec=fut.result()
            with lock:
                done+=1
                with open(args.out,'a') as fh:
                    fh.write(json.dumps(rec,ensure_ascii=False)+'\n')
                print(f"[{done}/{len(rows)}] {rec['id']} {'ERR' if 'error' in rec else ('OK' if rec['grade']['prompt_level_strict_acc'] else 'no')} {rec.get('usage',{}).get('completion_tokens','?')} tok {rec.get('wall_s',0):.0f}s", flush=True)
    print('elapsed',round(time.time()-t0),'s',flush=True)

if __name__=='__main__': main()
