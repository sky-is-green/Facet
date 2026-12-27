#!/usr/bin/env python3
"""Generate model-native calibration traces on synthetic non-eval prompts."""
import argparse, json, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def post(url, body, timeout):
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read().decode())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--url',required=True); ap.add_argument('--items',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--concurrency',type=int,default=2); ap.add_argument('--max-tokens',type=int,default=1536)
    ap.add_argument('--temperature',type=float,default=0.8); ap.add_argument('--top-p',type=float,default=0.95); ap.add_argument('--top-k',type=int,default=20)
    ap.add_argument('--effort',default='high'); ap.add_argument('--timeout',type=float,default=3600)
    a=ap.parse_args()
    rows=[json.loads(l) for l in open(a.items) if l.strip()]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text('')
    lock=threading.Lock(); t0=time.time(); done=0
    def one(it):
        body={'model':'qwen4','messages':[{'role':'user','content':it['prompt']}],
              'max_tokens':a.max_tokens,'temperature':a.temperature,'top_p':a.top_p,'top_k':a.top_k,'stream':False,
              'chat_template_kwargs':{'reasoning_effort':a.effort,'enable_thinking':True}}
        st=time.time()
        try:
            d=post(a.url,body,a.timeout); ch=d['choices'][0]; msg=ch.get('message',{})
            return {'id':it['id'],'category':it['category'],'prompt':it['prompt'],
                    'reasoning':msg.get('reasoning_content') or '','content':msg.get('content') or '',
                    'finish_reason':ch.get('finish_reason'),'usage':d.get('usage',{}),'wall_s':time.time()-st}
        except Exception as e:
            return {'id':it['id'],'category':it['category'],'prompt':it['prompt'],'error':f'{type(e).__name__}: {e}','wall_s':time.time()-st}
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs=[ex.submit(one,it) for it in rows]
        for f in as_completed(futs):
            rec=f.result()
            with lock:
                done+=1
                with out.open('a') as fh: fh.write(json.dumps(rec,ensure_ascii=False)+'\n')
                u=rec.get('usage') or {}
                print(f"[{done}/{len(rows)}] {rec['id']} {rec['category']} {'ERR' if 'error' in rec else rec.get('finish_reason','')} {u.get('completion_tokens','?')} tok {rec.get('wall_s',0):.0f}s"+(f" {rec['error']}" if 'error' in rec else ''),flush=True)
    print('elapsed',round(time.time()-t0),'s',flush=True)
if __name__=='__main__': main()
