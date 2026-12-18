"""The group's ONE feature table, data/shared/group_features.csv. Each member's Phase 3 writes its own
rows into it and reads them back from it. Columns are always used by name, never by position."""
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "data" / "shared" / "group_features.csv"


def write_rows(rows, member):
    """Replace this member's rows in the table (everyone else's rows are kept exactly as they are)."""
    table = pd.read_csv(PATH, dtype=str, keep_default_na=False)
    rows = rows.copy()
    if "image_id" not in rows:                                           # the shared picture name
        rows["image_id"] = [f"case_{c:05d}_z{s:03d}" if c >= 0 else "" for c, s in zip(rows["case"], rows["slice"])]
    old = (table["member"] == member).to_numpy()
    start = old.argmax() if old.any() else len(table)                    # keep the member's place in the file
    rest = table[~old]
    mine = rows[list(table.columns)].astype(str)
    pd.concat([rest.iloc[:start], mine, rest.iloc[start:]]).to_csv(PATH, index=False, lineterminator="\n")


def read_rows(member):
    """This member's rows only (the table also holds the other members' rows)."""
    table = pd.read_csv(PATH)
    return table[table["member"] == member].reset_index(drop=True)
