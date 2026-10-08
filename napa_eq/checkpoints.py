"""Atomic, fingerprinted checkpoints for completed experiment trials."""
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json
import os
import re
import tempfile
import warnings
import zipfile

import numpy as np
import pandas as pd


def _canonical(value):
    if is_dataclass(value):
        return _canonical(asdict(value))
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        content = _canonical(array.tolist()) if array.dtype.hasobject else sha256(array.tobytes()).hexdigest()
        return {"array": content, "dtype": array.dtype.str, "shape": list(array.shape)}
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot fingerprint {type(value).__name__}.")


def fingerprint(*values):
    return sha256(json.dumps(_canonical(values), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TrialCheckpoints:
    """A completed history and raw summary, committed together by atomic rename."""
    SCHEMA = 1

    def __init__(self, directory, name, context, source_files=()):
        self.directory = None
        if directory is None:
            return
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip(".") or "experiment"
        self.directory = Path(directory) / safe_name
        root = Path(__file__).resolve().parent
        sources = {name: sha256((root / name).read_bytes()).hexdigest() for name in source_files}
        self.context = fingerprint(self.SCHEMA, context, sources)

    def key(self, run_id, identity):
        return fingerprint(self.context, int(run_id), identity)

    def path(self, run_id, identity):
        return self.directory / f"trial_{int(run_id) + 1:03d}_{self.key(run_id, identity)}.zip"

    def load(self, run_id, identity):
        if self.directory is None:
            return None
        path = self.path(run_id, identity)
        if not path.exists():
            return None
        try:
            with zipfile.ZipFile(path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                if manifest["key"] != self.key(run_id, identity) or not manifest["complete"]:
                    raise ValueError("Checkpoint identity or completion marker does not match.")
                history_bytes = archive.read("history.json")
                summary_bytes = archive.read("summary.json")
                if fingerprint(history_bytes.hex(), summary_bytes.hex()) != manifest["checksum"]:
                    raise ValueError("Checkpoint checksum does not match.")
                history = pd.read_json(StringIO(history_bytes.decode()), orient="table", precise_float=True)
                history = history.astype(manifest["history_dtypes"])
                for column, positions in manifest["none_positions"].items():
                    history.loc[positions, column] = None
                history.attrs = manifest["history_attrs"]
                return history, json.loads(summary_bytes)
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
            warnings.warn(f"Ignoring incomplete or unreadable checkpoint {path.name}: {exc}", RuntimeWarning)
            return None

    def save(self, run_id, identity, history, summary):
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        history_bytes = history.to_json(orient="table", index=False, double_precision=15).encode()
        summary_bytes = json.dumps({key: _canonical(value) for key, value in summary.items()}).encode()
        manifest = dict(
            schema=self.SCHEMA, key=self.key(run_id, identity), complete=True,
            checksum=fingerprint(history_bytes.hex(), summary_bytes.hex()),
            history_attrs=_canonical(history.attrs),
            history_dtypes={column: str(dtype) for column, dtype in history.dtypes.items()},
            none_positions={
                column: [i for i, value in enumerate(history[column]) if value is None]
                for column in history.select_dtypes(include="object")
            },
        )
        descriptor, temporary = tempfile.mkstemp(prefix=".trial-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("history.json", history_bytes)
                    archive.writestr("summary.json", summary_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path(run_id, identity))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def import_legacy_gp_trial(csv_paths, experiment, run_id, expected, expected_observations):
    """Explicit opt-in: the caller asserts legacy CSVs used the current data/settings."""
    if csv_paths is None:
        return None
    history_path, raw_path = map(Path, csv_paths)
    if not history_path.is_file() or not raw_path.is_file():
        return None
    history, raw = pd.read_csv(history_path), pd.read_csv(raw_path)
    if not {"experiment", "run_id"}.issubset(history) or not {"experiment", "run_id"}.issubset(raw):
        raise ValueError("Legacy CSVs lack experiment/run identifiers; disable their import to recompute.")
    history = history[history.experiment.eq(experiment) & history.run_id.eq(run_id)].reset_index(drop=True)
    raw = raw[raw.experiment.eq(experiment) & raw.run_id.eq(run_id)]
    if not len(history) and not len(raw):
        return None
    if len(raw) != 1 or not len(history):
        raise ValueError("Legacy CSVs contain duplicate or incomplete trials; disable their import to recompute.")
    summary = raw.iloc[0].to_dict()
    for key, value in expected.items():
        if key not in summary:
            raise ValueError(f"Legacy CSV lacks {key}; disable its import to recompute.")
        actual = summary[key]
        if value is None:
            matches = pd.isna(actual)
        elif key == "length_scale":
            try:
                matches = np.isclose(float(actual), float(value), rtol=1e-12, atol=1e-12)
            except (TypeError, ValueError):
                matches = str(actual) == str(value)
        elif isinstance(value, (float, int, bool, np.number)):
            matches = pd.notna(actual) and np.isclose(actual, value, rtol=1e-12, atol=1e-12)
        else:
            matches = str(actual) == str(value)
        if not matches:
            raise ValueError(f"Legacy CSV {key} does not match; disable its import to recompute.")
    if summary.get("obs") != expected_observations or not np.array_equal(
        history["observed"].to_numpy(), np.arange(expected_observations + 1)
    ):
        raise ValueError("Legacy trial does not cover the requested observation budget.")
    summary["checkpoint_origin"] = "legacy_csv_assumed_current_context"
    return history, summary
