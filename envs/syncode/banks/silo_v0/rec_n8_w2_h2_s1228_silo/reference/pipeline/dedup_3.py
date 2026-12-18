def dedup_3(records):
    recs = records
    slot = {}
    for i, r in enumerate(recs):
        k = r["id"]
        if k not in slot or (r["ts"] < recs[slot[k]]["ts"]):
            slot[k] = i
    return [dict(recs[i]) for i in sorted(slot.values())]
