"""Hash checks for frozen experiment inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_input_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Verify one file's bytes and optional JSON-array record count."""

    path = Path(spec["path"])
    if not path.is_file():
        raise FileNotFoundError(f"frozen input is missing: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != spec["sha256"]:
        raise ValueError(
            f"frozen input hash mismatch for {path}: "
            f"expected {spec['sha256']}, got {actual_sha256}"
        )
    result: dict[str, Any] = {
        "path": str(path),
        "sha256": actual_sha256,
    }
    if "json_array_count" in spec:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ValueError(f"expected a JSON array in {path}")
        actual_count = len(value)
        if actual_count != int(spec["json_array_count"]):
            raise ValueError(
                f"frozen input count mismatch for {path}: "
                f"expected {spec['json_array_count']}, got {actual_count}"
            )
        result["json_array_count"] = actual_count
    return result


def verify_phase_inputs(config: Mapping[str, Any], phase: str) -> list[dict[str, Any]]:
    phase_specs = config["execution_inputs"].get(phase)
    if phase_specs is None:
        raise ValueError(f"no frozen input specification for phase {phase}")
    return [verify_input_spec(spec) for spec in phase_specs]
