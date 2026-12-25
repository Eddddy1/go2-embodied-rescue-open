# SPDX-License-Identifier: Apache-2.0
"""Load and verify the versioned Go2 scene-task package."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    directory: Path
    manifest: dict[str, Any]
    sensors: dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.manifest["id"])

    @property
    def version(self) -> str:
        return str(self.manifest["version"])

    @property
    def scene(self) -> Path:
        return self.directory / self.manifest["scene"]

    @property
    def initial_position(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.manifest["initial_position"])

    @property
    def initial_yaw(self) -> float:
        return float(self.manifest["initial_yaw"])

    @property
    def command(self) -> tuple[float, float, float]:
        return tuple(float(value) for value in self.manifest["command"])

    @property
    def route(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(
            tuple(float(value) for value in waypoint)
            for waypoint in self.manifest["route"]
        )

    @property
    def waypoint_radius_m(self) -> float:
        return float(self.manifest["waypoint_radius_m"])

    @property
    def episode_s(self) -> float:
        return float(self.manifest["episode_s"])


def load_task(directory: str | Path, *, verify_files=True) -> TaskSpec:
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing task manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "go2-scene-task/1":
        raise ValueError("unsupported task manifest schema")
    if manifest.get("runtime") != "go2-scene/1":
        raise ValueError("unsupported task runtime")
    for key in ("id", "version", "scene", "sensor_file", "initial_position",
                "initial_yaw", "command", "route", "waypoint_radius_m", "episode_s"):
        if key not in manifest:
            raise ValueError(f"task manifest missing {key}")
    scene = directory / manifest["scene"]
    sensor_path = directory / manifest["sensor_file"]
    if not scene.is_file() or not sensor_path.is_file():
        raise ValueError("task scene or sensors file is missing")
    sensors = json.loads(sensor_path.read_text(encoding="utf-8"))
    if sensors.get("schema_version") != "go2-sensors/1":
        raise ValueError("unsupported sensors schema")
    if verify_files:
        expected = manifest.get("files", {})
        for name in (manifest["scene"], manifest["sensor_file"]):
            digest = expected.get(name)
            if digest is not None and _sha256(directory / name) != digest:
                raise ValueError(f"task file SHA-256 mismatch: {name}")
    return TaskSpec(directory, manifest, sensors)


def find_reference_tasks(package_root: str | Path) -> dict[str, Path]:
    root = Path(package_root).resolve() / "reference-tasks"
    catalog_path = root / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, list) or not catalog:
        raise ValueError("reference task catalog must be a non-empty list")
    result = {}
    for entry in catalog:
        task_id = str(entry["id"])
        version = str(entry["version"])
        directory = root / task_id
        manifest_path = directory / "manifest.json"
        if _sha256(manifest_path) != entry["sha256"]:
            raise ValueError(f"reference task manifest SHA-256 mismatch: {task_id}")
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if loaded["id"] != task_id or str(loaded["version"]) != version:
            raise ValueError(f"reference task identity mismatch: {task_id}")
        result[task_id] = directory
    return result
