#!/usr/bin/env python3
"""Continue capped reasoning/coding samples from their exact truncated prefix.

Uses llama.cpp server continue_final_message (reasoning_content or content)
so the model resumes the same trajectory with extra token budget instead of
starting a fresh sample.  Original raw records supply the prefixes; the
selection file supplies item prompts/ids.  Output records are compatible with
the strong-gate grading helpers: combined `reasoning`/`content` are stored.

NOTE: continuation is a diagnostic extension of the 32K/64K capped run; it is
not a fresh independent sample.
"""
from __future__ import annotations
import argparse, json, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--items', required=True, help='selection JSONL with id/prompt/answer/source')
    ap.add_argument('--raw', required=True, help='original capped result JSONL for prefixes')
    ap.add_argument('--out', required=True)
    ap.add_argument('--family', default='reasoning', choices=['reasoning', 'coding'])
    ap.add_argument('--extra-tokens', type=int, required=True)
    ap.add_argument('--concurrency', type=int, default=1)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=20)
    ap.add_argument('--effort', default='xhigh', choices=['high', 'xhigh', 'low', 'off'])
    ap.add_argument('--thinking', default='on', choices=['on', 'off'])
    ap.add_argument('--timeout', type=float, default=24 * 3600)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.items) if l.strip()]
    raw = {}
    for l in open(args.raw):
        if l.strip():
            r = json.loads(l)
            raw[r['id']] = r
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open():
            try:
                x = json.loads(l)
                if 'error' not in x:
                    done.add(x['id'])
            except Exception:
                pass
    todo = [it for it in rows if it['id'] not in done]
    print(f'continue: {len(rows)} selected, {len(done)} done, {len(todo)} to run', flush=True)
    if not todo:
        return 0
    lock = threading.Lock(); fh = out.open('a'); t0 = time.time(); finished = 0

    def one(it):
        old = raw[it['id']]
        pref_reason = old.get('reasoning') or ''
        pref_content = old.get('content') or ''
        mode = 'content' if pref_content.strip() else 'reasoning_content'
        assistant = {'role': 'assistant', 'content': pref_content, 'reasoning_content': pref_reason}
        body = {
            'model': 'qwen4',
            'messages': [
                {'role': 'user', 'content': it['prompt']},
                assistant,
            ],
            'continue_final_message': mode,
            'add_generation_prompt': False,
            'max_tokens': args.extra_tokens,
            'temperature': args.temperature,
            'top_p': args.top_p,
            'top_k': args.top_k,
            'stream': False,
            'chat_template_kwargs': {
                'reasoning_effort': args.effort,
                'enable_thinking': args.thinking == 'on',
            },
        }
        st = time.time()
        settings = {'extra_tokens': args.extra_tokens, 'mode': mode,
                    'temperature': args.temperature, 'top_p': args.top_p,
                    'top_k': args.top_k, 'effort': args.effort, 'thinking': args.thinking}
        try:
            data = post(args.url, body, args.timeout)
            choice = data['choices'][0]
            msg = choice.get('message', {})
            returned_reason = msg.get('reasoning_content') or ''
            returned_content = msg.get('content') or ''
            # The server echoes the prefilled continuation prefix in the returned
            # message fields (verified against prompt-token logs); prepend only
            # if a server/parser returns a true delta instead.
            full_reason = (returned_reason if returned_reason.startswith(pref_reason)
                           else pref_reason + returned_reason)
            full_content = (returned_content if returned_content.startswith(pref_content)
                            else pref_content + returned_content)
            delta_reason = returned_reason
            delta_content = returned_content
            return {
                'id': it['id'], 'family': args.family, 'source': it.get('source'),
                'prompt': it['prompt'], 'answer': it.get('answer'),
                'content': full_content, 'reasoning': full_reason,
                'finish_reason': choice.get('finish_reason'),
                'usage': data.get('usage', {}), 'wall_s': time.time() - st,
                'settings': settings,
                'continuation': {'mode': mode, 'delta_reasoning': delta_reason,
                                 'delta_content': delta_content,
                                 'prefix_reason_chars': len(pref_reason),
                                 'prefix_content_chars': len(pref_content)},
            }
        except Exception as e:
            return {'id': it['id'], 'error': f'{type(e).__name__}: {e}',
                    'wall_s': time.time() - st, 'settings': settings}

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one, it) for it in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                finished += 1
                u = rec.get('usage') or {}
                print(f"[{finished}/{len(todo)}] {rec['id']} {'ERR' if 'error' in rec else rec['finish_reason']} "
                      f"{u.get('completion_tokens','?')} tok {rec.get('wall_s',0):.0f}s"
                      + (f" {rec['error']}" if 'error' in rec else ""), flush=True)
                if finished % 5 == 0:
                    print(f"  elapsed {time.time()-t0:.0f}s", flush=True)
    fh.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
