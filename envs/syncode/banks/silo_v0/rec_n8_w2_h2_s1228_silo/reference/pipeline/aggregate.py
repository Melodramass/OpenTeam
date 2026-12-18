def aggregate(records):
    acc = {}
    for r in records:
        t = r["tenant"]
        acc[t] = acc.get(t, 0) + r["amt"]
    return {k: v for k, v in sorted(acc.items()) if v != 0}
