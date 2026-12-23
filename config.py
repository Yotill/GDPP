"""Paths for local daily drivers. Relative paths start at the JSON file."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    daily: Path
    thermal: Path
    oisst: Path
    rrs: Path
    land: Path
    cache: Path
    output: Path

    @classmethod
    def read(cls, filename):
        filename = Path(filename).expanduser().resolve()
        data = json.loads(filename.read_text(encoding="utf-8-sig"))
        names = {f.name for f in fields(cls)}
        if not isinstance(data, dict) or set(data) != names:
            raise ValueError(f"Config keys must be {sorted(names)}")
        result = {}
        for key, value in data.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Expected a path for {key}")
            result[key] = (filename.parent / Path(value).expanduser()).resolve()
        return cls(**result)
