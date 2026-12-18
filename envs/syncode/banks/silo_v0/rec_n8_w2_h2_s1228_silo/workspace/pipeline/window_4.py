def window_4(records):
    return [dict(r) for r in records if r["ts"] >= 6 and r["ts"] <= 60]
