"""Export the BigQuery marts to local Parquet so every Python step runs offline.

Usage: python -m elasticity.export
"""
from __future__ import annotations

import pandas as pd

from . import bq, config

TABLES = {
    "mart_stacked_panel": "SELECT * FROM {t}",
    "mart_unit_ext_flags": "SELECT * FROM {t}",
    "int_price_shocks": "SELECT * FROM {t}",
    "int_control_match": "SELECT * FROM {t}",
    "dim_item": "SELECT item_id, family, category_name, item_description, vendor_name, volume_ml, pack, "
                "sku_split_flag, first_week, last_week, lifetime_bottles FROM {t}",
}


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, sql in TABLES.items():
        df = bq.client().query(sql.format(t=bq.table(name))).result().to_dataframe()
        for c in df.columns:  # dbdate -> datetime64 for portable parquet
            if str(df[c].dtype) == "dbdate":
                df[c] = pd.to_datetime(df[c])
        df.to_parquet(config.DATA_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows -> data/{name}.parquet")


if __name__ == "__main__":
    main()
