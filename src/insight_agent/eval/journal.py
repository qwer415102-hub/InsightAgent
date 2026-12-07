"""Guard and recover the append-only benchmark prediction log."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def run_lock(output: Path) -> Iterator[None]:
    # An OS lock is released when a process dies. The lock file can be reused on resume.
    with (output / ".run.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("This output directory already has an active benchmark writer.") from None
        yield


def prediction_rows(path: Path, *, recover_tail: bool = False) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r+b" if recover_tail else "rb") as stream:
        for index, line in enumerate(stream, start=1):
            if not line.endswith(b"\n"):
                if not recover_tail:
                    raise ValueError(f"Prediction line {index} has no commit newline.")
                # A stopped process may have written only part of its last trial.
                # Save the exact bytes for inspection before removing that tail.
                with path.with_suffix(".incomplete").open("ab") as tail:
                    tail.write(line + b"\n")
                stream.truncate(stream.tell() - len(line))
                break
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                raise ValueError(f"Invalid complete prediction line {index}.") from None
            if not isinstance(row, dict):
                raise ValueError(f"Prediction line {index} is not a JSON object.")
            yield row


def append_prediction(stream, row: dict) -> None:
    data = json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
    stream.write(data + b"\n")
    stream.flush()
    os.fsync(stream.fileno())
