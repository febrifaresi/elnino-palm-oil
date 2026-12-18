"""Bronze layer: copy every raw file into Parquet without changing its content.

Each bronze table keeps the raw columns as strings-as-parsed, plus lineage columns:
_source (raw file name), _ingested_at (UTC), _row (1-based row number in the raw file).
A manifest records row counts and the SHA-256 of each raw file so a rebuild can
prove it read the same inputs.
"""
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from config import BRONZE, RAW_FILES


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest() -> dict:
    BRONZE.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest = {"ingested_at": now, "tables": {}}
    for name, path in RAW_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file for {name}: {path}")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["_source"] = path.name
        df["_ingested_at"] = now
        df["_row"] = range(1, len(df) + 1)
        out = BRONZE / f"{name}.parquet"
        df.to_parquet(out, index=False)
        manifest["tables"][name] = {
            "raw_file": path.name,
            "rows": len(df),
            "columns": [c for c in df.columns if not c.startswith("_")],
            "sha256": sha256(path),
        }
        print(f"bronze  {name:38s} {len(df):6d} rows")
    (BRONZE / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ingest()
