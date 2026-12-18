#!/bin/bash
# Exit 0 only if every suite the base image uses answers from the 2026-06-01 snapshot.
ok=0
for s in jammy jammy-updates jammy-security jammy-backports; do
  c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 https://snapshot.ubuntu.com/ubuntu/20260601T000000Z/dists/$s/InRelease)
  echo "$s $c"; [ "$c" = 200 ] || ok=1
done
exit $ok
