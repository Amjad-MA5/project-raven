#!/usr/bin/env python
"""Prompt-driven marking: the model chooses WHICH numbered candidate shapes match a text instruction. It never draws.

usage:
  python vlm_mark.py --model <id> --prompt "mark arrows on road" \
      --tile t1:t1_clean.png:t1_overlay.png:1,2,3  [--tile ...]  [--runs 3] [--effort low] --out result.json [--dry-run]

A tile spec is  name:clean.png:overlay.png:comma-separated candidate ids  (ids drawn as numbers on the overlay).
Per tile and run the model returns {selected, unsure, object_visible, note}. An id is in the final selection when a STRICT MAJORITY of
runs selected it. Ids outside the tile's candidate list are dropped and counted in invalid_ids. An empty selection is a valid answer.
Auth: OPENAI_API_KEY from the environment (never written to disk or printed). Model id is required (see vlm_trace_openai.py --list-models).
"""
import argparse, base64, concurrent.futures as cf, json, os, sys

SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"selected": {"type": "array", "items": {"type": "integer"}},
                         "unsure": {"type": "array", "items": {"type": "integer"}},
                         "object_visible": {"type": "boolean"},
                         "note": {"type": "string"}},
          "required": ["selected", "unsure", "object_visible", "note"]}

def build_prompt(instruction, ids):
    return (f"You are helping to mark objects in a top-down render of a drone-photogrammetry point cloud (north up). Image 1 is the plain "
            f"true-colour view. Image 2 is the same view with {len(ids)} numbered candidate shapes outlined in red with yellow numbers. "
            f"The candidates come from a simple brightness detector, NOT from an object detector: a real object may be split into several "
            f"candidates, may be missing entirely, and many candidates are other things (lane dashes, edge lines, stains).\n"
            f"Instruction from the user: \"{instruction}\"\n"
            f"Candidate ids: {', '.join(map(str, ids))}.\n"
            f"For each candidate decide whether it is part of something the instruction asks to mark, judging from image 1. Select ONLY candidates "
            f"that clearly belong to such an object. If no such object is visible in this view, select nothing and set object_visible=false: an empty "
            f"selection is a correct answer. If unsure about a candidate, do not select it; list it under 'unsure'. Never output an id that is not in the list.")

def b64(path):
    return base64.b64encode(open(path, 'rb').read()).decode()

def call(client, model, prompt, images, effort, max_out):
    content = [{"type": "input_text", "text": prompt}] + [{"type": "input_image", "image_url": f"data:image/png;base64,{b64(p)}", "detail": "high"} for p in images]
    kw = dict(model=model, input=[{"role": "user", "content": content}], max_output_tokens=max_out,
              text={"format": {"type": "json_schema", "name": "mark_candidates", "schema": SCHEMA, "strict": True}})
    if effort: kw["reasoning"] = {"effort": effort}
    r = client.responses.create(**kw)
    return json.loads(r.output_text)

def parse_tile(spec):
    name, clean, overlay, ids = spec.split(':')
    return dict(name=name, clean=clean, overlay=overlay, ids=[int(i) for i in ids.split(',') if i])

def aggregate(runs, ids):
    allowed = set(ids); votes = {i: 0 for i in ids}; unsure = {i: 0 for i in ids}; invalid = set(); ok = 0; visible = 0
    for r in runs:
        if 'error' in r: continue
        ok += 1; visible += bool(r['object_visible'])
        for i in set(r['selected']):
            (votes.__setitem__(i, votes[i] + 1) if i in allowed else invalid.add(i))
        for i in set(r['unsure']):
            if i in allowed: unsure[i] += 1
    sel = [i for i in ids if ok and votes[i] > ok / 2]
    return dict(selected=sel, votes=votes, unsure_votes={i: u for i, u in unsure.items() if u}, runs_ok=ok, runs_saying_object_visible=visible, invalid_ids=sorted(invalid))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--prompt', required=True); ap.add_argument('--tile', action='append', required=True)
    ap.add_argument('--runs', type=int, default=3); ap.add_argument('--effort', default=None, help='reasoning effort, e.g. low|medium|high (omit to use the model default)')
    ap.add_argument('--max-output-tokens', type=int, default=16000); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', default='mark_result.json'); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(); tiles = [parse_tile(t) for t in a.tile]
    if a.dry_run:
        print(f"[dry-run] model={a.model} runs={a.runs} tiles={[(t['name'], len(t['ids'])) for t in tiles]}\n{build_prompt(a.prompt, tiles[0]['ids'])}"); return
    if not os.environ.get('OPENAI_API_KEY'): sys.exit('OPENAI_API_KEY is not set; nothing sent.')
    from openai import OpenAI
    client = OpenAI(max_retries=4, timeout=240)
    def one(job):
        t, k = job
        try: return t['name'], k, call(client, a.model, build_prompt(a.prompt, t['ids']), [t['clean'], t['overlay']], a.effort, a.max_output_tokens)
        except Exception as e: return t['name'], k, {'error': f"{type(e).__name__}: {str(e)[:200]}"}
    jobs = [(t, k) for t in tiles for k in range(a.runs)]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(one, jobs))
    out = dict(model=a.model, prompt=a.prompt, runs=a.runs, effort=a.effort, tiles={})
    for t in tiles:
        rs = [r for n, k, r in res if n == t['name']]
        out['tiles'][t['name']] = dict(ids=t['ids'], raw=rs, **aggregate(rs, t['ids']))
    out['selected_all'] = {n: v['selected'] for n, v in out['tiles'].items()}
    json.dump(out, open(a.out, 'w'), indent=1)
    for n, v in out['tiles'].items(): print(f"{n}: selected {v['selected']} | votes {v['votes']} | runs ok {v['runs_ok']}/{a.runs} | object_visible in {v['runs_saying_object_visible']} | invalid {v['invalid_ids']}")
    errs = [r['error'] for _, _, r in res if 'error' in r]
    if errs: print('ERRORS:', errs[:3])

if __name__ == '__main__':
    main()
