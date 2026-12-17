"""Run the project's BigQuery SQL.

Each sql/*.sql file holds named statements separated by `-- name: <id>` markers.
Statements whose id starts with `create_` materialize tables in the project dataset;
all others are SELECTs whose results are saved to reports/bigquery_outputs/<file>__<id>.csv.
Placeholders like ${dataset} or ${min_shock} are filled from config.sql_params().
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from string import Template

import pandas as pd
from google.cloud import bigquery

from . import config

_client: bigquery.Client | None = None


def client() -> bigquery.Client:
    """BigQuery client. Uses application-default credentials if present, else the gcloud CLI token."""
    global _client
    if _client is None:
        try:
            import google.auth
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/bigquery"])
        except Exception:
            from google.oauth2.credentials import Credentials
            tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            creds = Credentials(tok)
        _client = bigquery.Client(project=config.PROJECT, credentials=creds)
        _client.create_dataset(bigquery.Dataset(f"{config.PROJECT}.{config.DATASET}"), exists_ok=True)
    return _client


def named_queries(path: Path) -> list[tuple[str, str]]:
    """Split a file on '-- name: <id>' markers -> [(id, query)]."""
    parts = re.split(r"^-- name:\s*(\w+)\s*$", path.read_text(), flags=re.M)
    return [(parts[i], parts[i + 1].strip().rstrip(";")) for i in range(1, len(parts), 2)]


def render(sql: str) -> str:
    return Template(sql).substitute(config.sql_params())


def query(sql: str) -> pd.DataFrame:
    return client().query(render(sql)).result().to_dataframe()


def run_file(filename: str, verbose: bool = True, start_at: str | None = None) -> dict[str, pd.DataFrame]:
    """Run every statement in a file (optionally starting at statement `start_at`)."""
    path = config.SQL_DIR / filename
    config.BQ_OUT.mkdir(parents=True, exist_ok=True)
    results, log = {}, []
    stmts = named_queries(path)
    if start_at:
        stmts = stmts[[n for n, _ in stmts].index(start_at):]
    for name, sql in stmts:
        job = client().query(render(sql))
        res = job.result()
        gb = (job.total_bytes_processed or job.total_bytes_billed or 0) / 1e9
        log.append({"file": filename, "query": name, "gb_processed": round(gb, 3)})
        if name.startswith("create_"):
            if verbose:
                print(f"[{filename}] {name}: table built ({gb:.2f} GB scanned)")
            continue
        df = res.to_dataframe()
        df.to_csv(config.BQ_OUT / f"{path.stem}__{name}.csv", index=False)
        results[name] = df
        if verbose:
            print(f"\n== {filename} :: {name} ({gb:.2f} GB)\n{df.to_string(index=False, max_rows=60)}")
    _append_cost_log(log)
    return results


def _append_cost_log(rows: list[dict]) -> None:
    p = config.BQ_OUT / "_bytes_processed.json"
    hist = json.loads(p.read_text()) if p.exists() else {}
    for r in rows:
        hist[f"{r['file']}::{r['query']}"] = r["gb_processed"]
    p.write_text(json.dumps(hist, indent=1, sort_keys=True))


def table(name: str) -> str:
    return f"`{config.PROJECT}.{config.DATASET}.{name}`"
