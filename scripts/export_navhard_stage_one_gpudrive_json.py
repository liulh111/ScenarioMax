#!/usr/bin/env python
"""Convert a NAVHARD Stage One index CSV to validated GPUDrive JSON."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any


os.environ.setdefault("MPLCONFIGDIR", "/tmp")

SCENARIOMAX_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIOMAX_ROOT))
sys.path.insert(0, str(SCENARIOMAX_ROOT / "devkit" / "nuplan-devkit"))

from export_nuplan_token_obs import (  # noqa: E402
    _ensure_collision_manager_fallback,
    _ensure_jsonable,
)
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario  # noqa: E402
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (  # noqa: E402
    ScenarioExtractionInfo,
)
from scenariomax.raw_to_unified.datasets.nuplan.extractor import convert_nuplan_scenario  # noqa: E402
from scenariomax.unified_to_gpudrive.convert_to_json import convert as convert_to_gpudrive_json  # noqa: E402


TRAJECTORY_FIELDS = ("position", "heading", "velocity", "valid")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nuplan-maps-root", type=Path, required=True)
    parser.add_argument("--dataset-version", default="navsim_token_eval")
    parser.add_argument("--scenario-duration", type=float, default=9.0)
    parser.add_argument("--subsample-ratio", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _load_index(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    required = {"token", "timestamp", "log_name", "nuplan_db_path", "map_name"}
    if not rows:
        raise ValueError(f"Index is empty: {path}")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Index is missing columns: {sorted(missing)}")
    return rows


def _build_scenario(args: argparse.Namespace, row: dict[str, str]) -> NuPlanScenario:
    db_path = Path(row["nuplan_db_path"]).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"nuPlan DB not found: {db_path}")

    return NuPlanScenario(
        data_root=str(db_path.parent),
        log_file_load_path=str(db_path),
        initial_lidar_token=row["token"],
        initial_lidar_timestamp=int(row["timestamp"]),
        scenario_type=f"navhard_stage_one+{row['token']}",
        map_root=str(args.nuplan_maps_root.expanduser().resolve()),
        map_version="nuplan-maps-v1.0",
        map_name=row["map_name"],
        scenario_extraction_info=ScenarioExtractionInfo(
            scenario_duration=args.scenario_duration,
            subsample_ratio=args.subsample_ratio,
        ),
        ego_vehicle_parameters=get_pacifica_parameters(),
    )


def _validate_scenario_start(scenario: NuPlanScenario, row: dict[str, str]) -> None:
    expected_token = row["token"]
    expected_timestamp = int(row["timestamp"])
    if scenario.token != expected_token:
        raise ValueError(f"Scenario token {scenario.token} != index token {expected_token}")
    if scenario._lidarpc_tokens[0] != expected_token:
        raise ValueError(
            f"iteration 0 token {scenario._lidarpc_tokens[0]} != current-frame token {expected_token}"
        )
    actual_timestamp = scenario.get_time_point(0).time_us
    if actual_timestamp != expected_timestamp:
        raise ValueError(
            f"iteration 0 timestamp {actual_timestamp} != current-frame timestamp {expected_timestamp}"
        )


def _validate_json(
    args: argparse.Namespace,
    row: dict[str, str],
    unified_scenario: Any | None,
    scenario_json: dict[str, Any],
) -> int:
    token = row["token"]
    timestamp = int(row["timestamp"])
    interval = 0.05 / args.subsample_ratio
    base_steps = round(args.scenario_duration / interval)
    valid_step_counts = {base_steps -x for x in range(-10, 10)}

    if unified_scenario is not None:
        timesteps = unified_scenario["metadata"]["timesteps"]
        if len(timesteps) not in valid_step_counts:
            raise ValueError(
                f"Expected {sorted(valid_step_counts)} timesteps, got {len(timesteps)}"
            )
        if abs(float(timesteps[0])) > 1e-6:
            raise ValueError(f"Timesteps must start at 0.0, got {timesteps[0]}")
        for index, timestep in enumerate(timesteps):
            expected_time = index * interval
            if abs(float(timestep) - expected_time) > 1e-5:
                raise ValueError(
                    f"Invalid timestep at index {index}: expected {expected_time}, got {timestep}"
                )
    if scenario_json["scenario_id"] != token:
        raise ValueError(f"JSON scenario_id {scenario_json['scenario_id']} != current-frame token {token}")
    if int(scenario_json["metadata"]["initial_lidar_timestamp"]) != timestamp:
        raise ValueError("JSON initial_lidar_timestamp does not match the NAVSIM current frame")

    objects = scenario_json["objects"]
    if not objects:
        raise ValueError("GPUDrive JSON contains no objects")
    sdc_index = int(scenario_json["metadata"]["sdc_track_index"])
    if not 0 <= sdc_index < len(objects):
        raise ValueError(f"Invalid sdc_track_index: {sdc_index}")
    sdc = objects[sdc_index]
    if not sdc["is_sdc"] or not sdc["valid"][0]:
        raise ValueError("SDC is not valid at JSON frame 0")
    position = sdc["position"][0]
    if max(abs(float(position[axis])) for axis in ("x", "y", "z")) > 1e-4:
        raise ValueError(f"SDC frame 0 is not at the current-frame origin: {position}")

    num_steps = len(sdc["position"])
    if num_steps not in valid_step_counts:
        raise ValueError(f"Expected {sorted(valid_step_counts)} SDC states, got {num_steps}")
    for object_index, obj in enumerate(objects):
        for field in TRAJECTORY_FIELDS:
            if field not in obj:
                raise ValueError(f"Object {object_index} is missing trajectory field {field}")
            if len(obj[field]) != num_steps:
                raise ValueError(
                    f"Object {object_index} field {field} has {len(obj[field])} states; "
                    f"expected {num_steps}"
                )
    return num_steps


def _convert_row(args: argparse.Namespace, row: dict[str, str]) -> dict[str, Any]:
    token = row["token"]
    output_path = args.output_dir / f"nuPlan_{args.dataset_version}_{token}.json"
    result: dict[str, Any] = {
        **row,
        "success": False,
        "status": "",
        "num_steps": 0,
        "json_path": str(output_path),
        "error": "",
    }

    try:
        scenario = _build_scenario(args, row)
        _validate_scenario_start(scenario, row)

        if output_path.is_file() and not args.overwrite:
            with output_path.open("r", encoding="utf-8") as file:
                scenario_json = json.load(file)
            result["num_steps"] = _validate_json(args, row, None, scenario_json)
            result["success"] = True
            result["status"] = "skipped_existing"
            return result

        unified_scenario = convert_nuplan_scenario(scenario, version=args.dataset_version)
        scenario_json = convert_to_gpudrive_json(unified_scenario)
        if scenario_json is None:
            raise RuntimeError("ScenarioMax returned no GPUDrive JSON")
        result["num_steps"] = _validate_json(args, row, unified_scenario, scenario_json)

        temp_path = output_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(_ensure_jsonable(scenario_json), file)
        temp_path.replace(output_path)
        result["success"] = True
        result["status"] = "exported"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = repr(exc)
        traceback.print_exc()

    return result


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_collision_manager_fallback()

    rows = _load_index(args.index)
    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['token']}", flush=True)
        result = _convert_row(args, row)
        results.append(result)
        if not result["success"]:
            print(f"Stopping after failed token {row['token']}", flush=True)
            break

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    success_count = sum(bool(result["success"]) for result in results)
    print(f"Processed {len(results)}/{len(rows)} scenes; successful: {success_count}")
    print(f"Manifest: {manifest_path}")
    if success_count != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
