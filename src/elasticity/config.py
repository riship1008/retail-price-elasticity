"""Paths, BigQuery locations and the pre-registered shock criteria."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
BQ_OUT = REPORTS / "bigquery_outputs"
ASSETS = ROOT / "assets"
METRICS = REPORTS / "metrics.json"
CRITERIA_PATH = ROOT / "config" / "shock_criteria.yaml"

PROJECT = os.environ.get("BQ_PROJECT", "ad-incrementability")
DATASET = os.environ.get("BQ_DATASET", "iowa_elasticity")
SOURCE = "bigquery-public-data.iowa_liquor_sales.sales"

PRE_WEEKS, POST_WEEKS, REF_K = 8, 12, -3
PLACEBO_PRE_WEEKS = 20  # extra-stable pre window for the in-time placebo
SHORT_RUN, STEADY = (1, 4), (5, 12)
DONUT = (-2, 2)


def criteria() -> dict:
    """Pre-registered shock definition (locked before outcomes were viewed)."""
    return yaml.safe_load(CRITERIA_PATH.read_text())


def sql_params() -> dict:
    p = {"project": PROJECT, "dataset": DATASET, "source": SOURCE,
         "pre": PRE_WEEKS, "post": POST_WEEKS, "placebo_pre": PLACEBO_PRE_WEEKS}
    if CRITERIA_PATH.exists():
        p.update(criteria())
    return p
