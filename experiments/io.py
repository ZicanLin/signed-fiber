"""File formats shared by the experiment runners and their independent repeats."""

import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


@contextmanager
def _output(path: Path):
    # A reader may be checking for a completed run while the worker is still writing.
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", newline="", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    with _output(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def atomic_json(path: Path, value: object, *, allow_nan: bool = True) -> None:
    with _output(path) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=allow_nan)
        stream.write("\n")


def write_metrics(path: Path, value: object) -> None:
    atomic_json(path, value, allow_nan=False)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    with _output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
