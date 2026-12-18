def format(table):
    items = sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    return ['{k},{v}'.format(k=k, v=v) for k, v in items]
