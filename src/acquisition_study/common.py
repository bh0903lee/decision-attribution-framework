"""Shared I/O utility: the append-only row journal."""
import json
from pathlib import Path


class AuditRows(list):
    """Append-only journal of completed rows; an interrupted run leaves its partial file in place."""
    def __init__(self,out):
        super().__init__();self.path=Path(out)/'rows.partial.jsonl'
        if self.path.exists():raise ValueError('An incomplete row journal already exists')
    def append(self,row):
        with self.path.open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        super().append(row)
