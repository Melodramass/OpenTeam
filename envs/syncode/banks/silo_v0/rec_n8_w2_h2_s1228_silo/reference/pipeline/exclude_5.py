def exclude_5(records):
    return [dict(r) for r in records if not r['id'].startswith('dbg')]
