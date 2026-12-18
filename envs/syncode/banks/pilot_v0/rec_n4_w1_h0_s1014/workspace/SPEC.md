# Specification: rec_n4_w1_h0_s1014

The program is a fixed pipeline of components. `pipeline/runner.py` wires them together and must not be changed. Each component lives in `pipeline/<name>.py` and exposes one function with the same name. Components receive only their declared inputs and must not mutate them.

## Pipeline wiring

- `parse_events_1` <- input events_1   [PROVIDED (already implemented)]
- `dedup_2` <- parse_events_1   [TO IMPLEMENT]
- `aggregate` <- dedup_2   [TO IMPLEMENT]
- `format` <- aggregate   [TO IMPLEMENT]
- program output = `format`

## Component contracts

### parse_events_1

```python
def parse_events_1(lines: list[str]) -> list[dict]:
```

- Each line holds five fields separated by ',', in this order: tenant, ts, cur, id, amt. Strip whitespace around each field.
- Skip blank lines, lines starting with '#', lines with the wrong number of fields, lines with an empty tenant, id or cur, and lines whose ts or amt is not an integer (an optional leading + or - is allowed).
- Output one record per kept line, in input order: {"tenant": str, "id": str, "ts": int, "amt": int, "cur": str}. cur is upper-cased; id is kept as written.
- Tenant names are converted to lower case.
- Records with a negative amount are dropped.

### dedup_2

```python
def dedup_2(records: list[dict]) -> list[dict]:
```

- Remove duplicate records. Output the surviving records in their original input order.
- Two records are duplicates when they have the same id, regardless of tenant.
- Within a duplicate group keep the last record in input order.

### aggregate

```python
def aggregate(records: list[dict]) -> dict[str, int]:
```

- Build a table {tenant: value} with keys in ascending order.
- value = sum of amt.
- Tenants whose value is 0 are kept.

### format

```python
def format(table: dict[str, int]) -> list[str]:
```

- Render the table as a list of strings, one per entry.
- Order by value descending, ties by key ascending.
- Keep only the first 4 lines after ordering.
- Each line is formatted as 'KEY,VALUE'.
