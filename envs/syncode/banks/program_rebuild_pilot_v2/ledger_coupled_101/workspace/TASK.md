# Ledger reconstruction
Implement a Python 3 program `main.py`. Each invocation reads ONE JSON request
from stdin and exits. Internal files, functions and architecture are your choice.
The submitted program must work without access to the reference query service.

Requests have operation="report" (default), sources (a map of north/south/west to
record lists), rates (currency -> [integer numerator, positive integer denominator]),
config and options. A record has nonempty string tenant/id/cur and integer ts/amt.
Sources are processed in north, south, west order, preserving input order within each.
Missing sources are empty; missing rates defaults to {"USD": [1,1]}.
Currency codes on records are uppercased. Extra record fields are ignored.

The program normalizes tenants and negative amounts per source, deduplicates globally,
filters timestamps, converts currency with exact rational arithmetic, and sums per tenant.
Configuration defaults: lo=10, hi=50, dedup=true, sort="key". Both config and options
can override these. Sort "key" means tenant ascending; "value" means total descending,
breaking ties by tenant ascending. Zero totals are retained. Empty output is {"totals":[]}.
Output on success: JSON {"totals":[{"tenant":STRING,"amount":INTEGER}, ...]} on stdout,
empty stderr, exit 0. JSON whitespace/key order is immaterial; list order matters.

Compatibility details are intentionally undocumented. Query the reference to discover:
tenant upper/lower case; negative amounts keep/drop/absolute; whether sources share these
rules; window endpoint inclusion; duplicate identity (id or tenant+id), survivor
(first/last/latest timestamp; latest ties keep first); dedup versus window order;
config versus options precedence; rounding (floor/truncate/nearest ties-to-even),
rounding each converted record versus each final tenant sum; invalid records skip/error;
and unknown currencies skip/error. No rule changes during an episode.

Errors have empty stdout, JSON {"error":CODE} on stderr, exit 2. Codes:
invalid_request (non-object request), unknown_operation, invalid_config (bad types,
lo>hi or unknown sort), invalid_source (unknown source or non-object sources),
invalid_rates (bad rational), invalid_record, unknown_currency. Validation precedes
normalization, which precedes dedup/window, which precedes currency conversion.
Boolean values do not count as integers. Rate keys are used as given.

Use `python3 probe.py '<request JSON>'` to see stdout/stderr/exit status and a probe_id.
All agents can query the same reference. The allowance is shared. This is a black-box
service: source code and final tests are unavailable. Use `python3 run_tests.py` for
the small documented examples, and write your own differential/regression tests.
The whole shared working directory is the final submission; only main.py is required.
