def dedup_2(records):
    recs = records
    slot = {}
    for i, r in enumerate(recs):
        k = r["id"]
        if k not in slot or (True):
            slot[k] = i
    return [dict(recs[i]) for i in sorted(slot.values())]
