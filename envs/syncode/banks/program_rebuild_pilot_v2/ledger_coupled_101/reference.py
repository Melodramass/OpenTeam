import json, math, sys
from fractions import Fraction
def behavior(request, rules):
    """Observable interpreter. No source of randomness or environment dependence."""
    def error(message):
        return {"stdout": "", "stderr": json.dumps({"error": message}, sort_keys=True) + "\n", "returncode": 2}

    def rounded(x):
        if rules["rounding"] == "floor":
            return math.floor(x)
        if rules["rounding"] == "trunc":
            return int(x)
        return round(x)

    if not isinstance(request, dict):
        return error("invalid_request")
    if request.get("operation", "report") != "report":
        return error("unknown_operation")
    config, options = request.get("config", {}), request.get("options", {})
    if not isinstance(config, dict) or not isinstance(options, dict):
        return error("invalid_config")
    settings = {"lo": 10, "hi": 50, "dedup": True, "sort": "key"}
    for layer in ((config, options) if rules["precedence"] == "options" else (options, config)):
        settings.update(layer)
    if (type(settings["lo"]) is not int or type(settings["hi"]) is not int
            or settings["lo"] > settings["hi"] or type(settings["dedup"]) is not bool
            or settings["sort"] not in ("key", "value")):
        return error("invalid_config")
    sources = request.get("sources", {})
    if not isinstance(sources, dict) or any(k not in rules["sources"] for k in sources):
        return error("invalid_source")
    rates = request.get("rates", {"USD": [1, 1]})
    if not isinstance(rates, dict) or any(not isinstance(v, list) or len(v) != 2
            or any(type(x) is not int for x in v) or v[1] <= 0 for v in rates.values()):
        return error("invalid_rates")
    records = []
    for name in rules["sources"]:
        rows = sources.get(name, [])
        if not isinstance(rows, list):
            return error("invalid_record")
        profile = rules["profiles"][name]
        for r in rows:
            valid = (isinstance(r, dict) and isinstance(r.get("tenant"), str) and r["tenant"]
                     and isinstance(r.get("id"), str) and r["id"]
                     and isinstance(r.get("cur"), str) and r["cur"]
                     and type(r.get("ts")) is int and type(r.get("amt")) is int)
            if not valid:
                if rules["invalid"] == "error":
                    return error("invalid_record")
                continue
            row = dict(r)
            row["tenant"] = row["tenant"].upper() if profile["case"] == "upper" else row["tenant"].lower()
            row["cur"] = row["cur"].upper()
            if row["amt"] < 0:
                if profile["negative"] == "drop":
                    continue
                if profile["negative"] == "abs":
                    row["amt"] = -row["amt"]
            records.append(row)

    def window(rows):
        return [r for r in rows
                if (r["ts"] >= settings["lo"] if rules["lo_inclusive"] else r["ts"] > settings["lo"])
                and (r["ts"] <= settings["hi"] if rules["hi_inclusive"] else r["ts"] < settings["hi"])]

    def dedup(rows):
        if not settings["dedup"]:
            return rows
        chosen = {}
        for i, r in enumerate(rows):
            key = r["id"] if rules["identity"] == "id" else (r["tenant"], r["id"])
            if key not in chosen or rules["keep"] == "last" or (
                    rules["keep"] == "latest" and r["ts"] > rows[chosen[key]]["ts"]):
                chosen[key] = i
        return [rows[i] for i in sorted(chosen.values())]

    records = window(dedup(records)) if rules["order"] == "dedup_first" else dedup(window(records))
    totals = {}
    for r in records:
        rate = rates.get(r["cur"])
        if rate is None:
            if rules["unknown_currency"] == "error":
                return error("unknown_currency")
            continue
        value = Fraction(r["amt"] * rate[0], rate[1])
        if rules["round_stage"] == "record":
            value = rounded(value)
        totals[r["tenant"]] = totals.get(r["tenant"], 0) + value
    totals = {k: rounded(v) for k, v in totals.items()}
    keys = sorted(totals, key=(lambda k: (-totals[k], k)) if settings["sort"] == "value" else None)
    result = {"totals": [{"tenant": k, "amount": totals[k]} for k in keys]}
    return {"stdout": json.dumps(result, sort_keys=True) + "\n", "stderr": "", "returncode": 0}

r = behavior(json.load(sys.stdin), {'sources': ['north', 'south', 'west'], 'profiles': {'north': {'case': 'upper', 'negative': 'abs'}, 'south': {'case': 'upper', 'negative': 'abs'}, 'west': {'case': 'upper', 'negative': 'abs'}}, 'precedence': 'config', 'invalid': 'error', 'lo_inclusive': False, 'hi_inclusive': False, 'identity': 'id', 'keep': 'last', 'order': 'window_first', 'rounding': 'half_even', 'round_stage': 'record', 'unknown_currency': 'error'})
sys.stdout.write(r['stdout'])
sys.stderr.write(r['stderr'])
sys.exit(r['returncode'])
