#!/usr/bin/env python3
"""Run the documented examples against solution/tabkit."""
import json, os, subprocess, tempfile
cases = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples.json")))
entry = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solution", "tabkit")
ok = 0
for i, c in enumerate(cases):
    with tempfile.TemporaryDirectory() as d:
        for name, text in c["request"]["files"].items():
            open(os.path.join(d, name), "w").write(text)
        try:
            p = subprocess.run([entry] + c["request"]["argv"], input=c["request"]["stdin"], cwd=d,
                               capture_output=True, text=True, timeout=5)
            got = dict(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)
        except Exception as e:
            got = dict(stdout="", stderr=str(e), returncode=-1)
    passed = got == c["expected"]
    ok += passed
    print(json.dumps(dict(case=i, argv=c["request"]["argv"], **{"pass": passed})))
print(f"{ok}/{len(cases)} public examples pass")
