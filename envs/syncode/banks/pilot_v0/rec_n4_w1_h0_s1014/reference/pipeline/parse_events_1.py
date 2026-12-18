import re

_INT = re.compile(r"^[+-]?\d+$")


def parse_events_1(lines):
    out = []
    for line in lines:
        line = line.strip()
        if line == "" or line[0] == "#":
            continue
        cols = [c.strip() for c in line.split(',')]
        if len(cols) != 5:
            continue
        tenant, rid, ts, amt, cur = cols[0], cols[3], cols[1], cols[4], cols[2]
        if not (tenant and rid and cur and _INT.match(ts) and _INT.match(amt)):
            continue
        amt = int(amt)
        if amt < 0:
            continue
        out.append({"tenant": tenant.lower(), "id": rid, "ts": int(ts), "amt": amt, "cur": cur.upper()})
    return out
