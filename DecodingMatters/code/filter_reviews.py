"""Stream filter for huge review files (Books: ~51M reviews): keep the lines with unixReviewTime >= SINCE.

Usage: zcat Books.json.gz | python code/filter_reviews.py <unix time> > data/Books_5.json
"""
import json
import sys

since = int(sys.argv[1])
kept = total = 0
for line in sys.stdin:
    total += 1
    if int(json.loads(line)["unixReviewTime"]) >= since:
        sys.stdout.write(line)
        kept += 1
print(f"kept {kept} of {total} reviews", file=sys.stderr)
