import json, subprocess
cases = json.load(open("examples.json"))
for i,c in enumerate(cases):
    p = subprocess.run(["python3", "main.py"], input=json.dumps(c["request"]), text=True, capture_output=True, timeout=5)
    try:
        ok = p.returncode == c["expected"]["returncode"] and json.loads(p.stdout or "null") == json.loads(c["expected"]["stdout"] or "null") and json.loads(p.stderr or "null") == json.loads(c["expected"]["stderr"] or "null")
    except ValueError: ok = False
    print(json.dumps({"case":i,"pass":ok,"stdout":p.stdout,"stderr":p.stderr,"returncode":p.returncode}))
