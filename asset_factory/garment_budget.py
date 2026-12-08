"""Durable reservation for Surface garment runs, including interrupted runs."""
import hashlib
import json
import os
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import sqlite3

UNIT = 1_000_000
ITEM = 2 * UNIT
CAMPAIGN = 600 * UNIT


def item_key(graph):
    images = [Path(p) for n in graph.nodes.values() if n.kind == "image_input" for p in n.params.get("files", [])]
    # The first design image identifies the item even when detail photos change.
    if images:
        with images[0].open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    brief = [n.params.get("text", "").strip() for n in graph.nodes.values() if n.kind == "text_input"]
    return hashlib.sha256(json.dumps(brief, ensure_ascii=False).encode()).hexdigest()


class GarmentCampaign:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("OZOO_GARMENT_LEDGER",
                         Path.home() / ".local/share/ozoopipe/garment-training.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY,item TEXT NOT NULL, liability INTEGER NOT NULL, finished INTEGER NOT NULL)")

    def open(self, run, item, limit, *, per_item=True):
        with sqlite3.connect(self.path, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            total, same = db.execute("SELECT COALESCE(SUM(liability),0),COALESCE(SUM(CASE WHEN item=? THEN liability ELSE 0 END),0) FROM runs", (item,)).fetchone()
            remaining = CAMPAIGN - total
            if per_item:
                remaining = min(ITEM - same, remaining)
            if limit is not None:
                remaining = min(remaining, int(Decimal(str(limit))*UNIT))
            cap = max(0, remaining)
            db.execute("INSERT INTO runs VALUES (?,?,?,0)", (run, item, cap))
            return Decimal(cap) / UNIT

    def close(self, run, summary):
        amount = sum(Decimal(str(summary[k])) for k in ("spent_usd", "reserved_usd", "unconfirmed_usd"))
        charge = int((amount * UNIT).to_integral_value(rounding=ROUND_CEILING))
        with sqlite3.connect(self.path, timeout=30) as db:
            db.execute("UPDATE runs SET liability=?, finished=1 WHERE id=? AND finished=0", (charge, run))
