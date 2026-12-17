"""Run sql/*.sql on BigQuery in order (or only the files given as arguments).

Usage: python scripts/run_sql.py [01_explore_schema.sql ...]
       python scripts/run_sql.py 02_stg_transactions.sql:create_item_year_tier   # resume at a statement
"""
import sys

from elasticity import bq, config

args = sys.argv[1:]
start = None
if args and ":" in args[0]:          # e.g. 02_stg_transactions.sql:create_item_year_tier
    args[0], start = args[0].split(":")
files = args or sorted(p.name for p in config.SQL_DIR.glob("*.sql"))
for f in files:
    bq.run_file(f, start_at=start)
    start = None
