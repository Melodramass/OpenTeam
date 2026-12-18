def merge(stream_1, stream_2):
    rows = [(r["ts"], si, ri, r) for si, s in enumerate((stream_1, stream_2,)) for ri, r in enumerate(s)]
    rows.sort(key=lambda t: t[:3])
    return [dict(t[3]) for t in rows]
