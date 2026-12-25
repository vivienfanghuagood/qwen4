import json, urllib.request, re, sys, time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50

PROMPT = """Answer the following questions as best you can. You have access to the following:

Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.

Question: Leah had 32 chocolates and her sister gave her 39 more. How many chocolates does she have now?
Answer: Leah had 32 chocolates. Her sister gave her 39 more, so she now has 32 + 39 = 71. The answer is 71.

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason had 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.

Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?
Answer: Shawn had 5 toys. He got 2 from mom, so after that he has 5 + 2 = 7. Then he got 2 more from his dad. He now has 7 + 2 = 9. The answer is 9.

Question: There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?
Answer: There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29.

Question: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?
Answer: Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33. The answer is 33.

Question: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?
Answer: Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.

Question: {question}
Answer:"""

def norm(s):
    s = s.replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return m.group(0) if m else None

def gen(prompt, max_tokens=512):
    # stop at the next few-shot "Question:" — the base model otherwise keeps
    # self-generating extra Q&A pairs after answering, which corrupts number
    # extraction (verified 2026-12-24: model answers correctly, then rambles).
    body = {"prompt": prompt, "temperature": 0, "max_tokens": max_tokens,
            "stop": ["\n\nQuestion:"], "ignore_eos": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer profkey123"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["text"]

data = [json.loads(l) for l in open("/workspace/gsm_test.jsonl")][:N]
ok = 0
t0 = time.time()
for i, ex in enumerate(data):
    gold = norm(ex["answer"].split("####")[-1])
    try:
        out = gen(PROMPT.format(question=ex["question"]))
    except Exception as e:
        print(f"[{i}] ERROR {e}", flush=True)
        continue
    if "####" in out:
        pred = norm(out.split("####")[-1])
    else:
        m = re.search(r"[Aa]nswer is\s*:?\s*(-?\d[\d,]*(?:\.\d+)?)", out)
        if m:
            pred = norm(m.group(1))
        else:
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", out)
            pred = norm(nums[-1]) if nums else None
    hit = (pred == gold)
    ok += hit
    if not hit:
        print(f"[{i}] MISS gold={gold} pred={pred} | {out[-120:]!r}", flush=True)
dt = time.time() - t0
print(f"PORT={PORT} ACC={ok}/{N} = {100.0*ok/N:.1f}%  time={dt:.0f}s  "
      f"({dt/N:.1f}s/q)", flush=True)