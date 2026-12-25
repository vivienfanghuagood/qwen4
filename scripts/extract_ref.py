#!/usr/bin/env python3
# Generate the accuracy reference ref/kl-ref.jsonl by teacher-forced logprob
# extraction against a RUNNING server. Run this ONCE against the baseline
# (all-TSW7-off) server launched via launch_baseline.sh, then stop it.
#
# For each fixed prompt (ref/prompts.jsonl) we request the prompt's per-position
# top-20 logprobs (return_logprob + logprob_start_len=0 + top_logprobs_num=20).
# Position 0 is null (no context); positions 1..N-1 carry the top-20 distribution
# that predicts each next token given the preceding prompt tokens.
#
# Output kl-ref.jsonl: one JSON line per prompt:
#   {"id": int, "prompt_tokens": int,
#    "top_logprobs": [null | [[logprob, token_id], ...20], ...]}
# The SAME prompts are re-scored by numcmp.py against the current server.
import json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "ref", "prompts.jsonl")
OUT = os.path.join(HERE, "ref", "kl-ref.jsonl")
HOST = os.environ.get("NUMCMP_HOST", "http://localhost:30000")
TOPK = 20

def gen(text):
    req = {"text": text,
           "sampling_params": {"temperature": 0, "max_new_tokens": 1},
           "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": TOPK}
    r = urllib.request.urlopen(urllib.request.Request(
        HOST + "/generate", data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"}), timeout=300)
    return json.loads(r.read().decode())

def main():
    prompts = [json.loads(l) for l in open(PROMPTS)]
    out = []
    tot = 0
    for p in prompts:
        mi = gen(p["text"])["meta_info"]
        itl = mi.get("input_top_logprobs")
        pt = mi.get("prompt_tokens")
        if itl is None:
            print(f"ERROR: prompt {p['id']}: no input_top_logprobs", file=sys.stderr)
            sys.exit(1)
        # store [logprob, token_id] per position (drop the null text field)
        top = [None if pos is None else [[e[0], e[1]] for e in pos] for pos in itl]
        npos = sum(1 for x in top if x)
        out.append({"id": p["id"], "prompt_tokens": pt, "top_logprobs": top})
        tot += pt or 0
        print(f"  prompt {p['id']}: prompt_tokens={pt} scored_positions={npos}")
    with open(OUT, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"wrote {len(out)} prompts, {tot} tokens -> {OUT}")

if __name__ == "__main__":
    main()