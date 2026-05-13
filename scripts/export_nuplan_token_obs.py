"""Export a single nuPlan token to ScenarioMax GPUDrive JSON and optional 2984-dim obs.

This script was built for token-level validation between:
1. a hand-written navsim -> gpudrive feature conversion, and
2. the official ScenarioMax nuPlan -> unified -> gpudrive conversion.

It supports two modes:
- json: build and save the official GPUDrive JSON for one token.
- obs: additionally load that JSON in GPUDrive and export the selected agent's
  classic 2984-dim observation.

The selected agent is specified in JSON object index space. The script maps it
to GPUDrive's internal simulator order, because GPUDrive reorders objects and
always places the SDC first internally.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("export_nuplan_token_obs")

DEFAULT_LOG_NAME = "2021.09.29.14.44.26_veh-28_00337_00504"
DEFAULT_TOKEN = "00016f8b45c25a1d"
DEFAULT_TIMESTAMP = 1632927205299614
DEFAULT_MAP_NAME = "us-ma-boston"
DEFAULT_MAP_VERSION = "nuplan-maps-v1.0"
DEFAULT_DATASET_VERSION = "navsim_token_eval"
DEFAULT_SCENARIO_DURATION = 9.0
DEFAULT_SUBSAMPLE_RATIO = 0.5


def _install_fake_jaxlib() -> None:
    """Patch missing jaxlib.xla_extension.ArrayImpl for gpudrive import paths."""
    if "jaxlib.xla_extension" in sys.modules:
        return

    fake_module = type(sys)("jaxlib.xla_extension")

    class _FakeArrayImpl:
        pass

    fake_module.ArrayImpl = _FakeArrayImpl
    sys.modules["jaxlib.xla_extension"] = fake_module


def _find_repo_root(start: Path) -> Path:
    """Find the ScenarioMax repo root even if the file is copied or renamed."""
    candidates = [start] + list(start.parents)
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (candidate / "scenariomax").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate ScenarioMax repo root from {start}")


def _prepend_sys_path(path: Path) -> None:
    if path.exists():
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _candidate_gpudrive_roots(repo_root: Path) -> list[Path]:
    candidates: list[Path] = []

    env_root = os.environ.get("GPUDRIVE_ROOT")
    env_build = os.environ.get("GPUDRIVE_BUILD_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    if env_build:
        candidates.append(Path(env_build).expanduser())

    candidates.extend(
        [
            repo_root.parent / "gpudrive",
            Path("/data/llh/navsim_workspace/gpudrive"),
            Path("/home/data/huxc/Internship/GPU_Drive"),
            Path("/home/data/huxc/Intership/GPU_DRIVE"),
        ]
    )

    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = str(candidate)
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(candidate)
    return deduped


def _configure_import_paths(repo_root: Path, include_gpudrive: bool) -> list[Path]:
    _prepend_sys_path(repo_root)
    _prepend_sys_path(repo_root / "devkit" / "nuplan-devkit")

    searched: list[Path] = []
    if include_gpudrive:
        for root in _candidate_gpudrive_roots(repo_root):
            searched.append(root)
            _prepend_sys_path(root)
            _prepend_sys_path(root / "build")
    return searched


def _ensure_collision_manager_fallback() -> None:
    """Make ScenarioMax JSON export work even when python-fcl is unavailable."""
    import trimesh

    try:
        trimesh.collision.CollisionManager()
        return
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "No FCL Available" not in message and "python-fcl" not in message:
            raise

    warnings.warn(
        "python-fcl is unavailable; skipping collision-based mark_as_expert labeling during GPUDrive JSON export.",
        RuntimeWarning,
        stacklevel=2,
    )

    class _NoOpCollisionManager:
        def add_object(self, *args: Any, **kwargs: Any) -> None:
            return None

        def in_collision_internal(self, return_names: bool = False):
            if return_names:
                return False, []
            return False

        def in_collision_other(self, other: Any, return_names: bool = False):
            if return_names:
                return False, []
            return False

    trimesh.collision.CollisionManager = _NoOpCollisionManager


def _import_nuplan_api() -> tuple[Any, Any, Any]:
    try:
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
        from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
    except Exception as exc:  # noqa: BLE001
        raise ModuleNotFoundError(
            "Failed to import nuPlan devkit APIs. Ensure the script runs inside a Python environment "
            "with ScenarioMax dependencies available, or that ScenarioMax/devkit/nuplan-devkit is present. "
            f"Original import error: {exc!r}"
        ) from exc

    return get_pacifica_parameters, NuPlanScenario, ScenarioExtractionInfo


def _import_scenariomax_converters() -> tuple[Any, Any]:
    _ensure_collision_manager_fallback()
    try:
        from scenariomax.raw_to_unified.datasets.nuplan.extractor import convert_nuplan_scenario
        from scenariomax.unified_to_gpudrive.convert_to_json import convert as convert_to_gpudrive_json
    except Exception as exc:  # noqa: BLE001
        raise ModuleNotFoundError(
            "Failed to import ScenarioMax conversion modules. This usually means the bundled nuplan-devkit "
            "was found, but one of the downstream dependencies required by scenariomax.raw_to_unified.datasets.nuplan.extractor "
            f"is still missing. Original import error: {exc!r}"
        ) from exc

    return convert_nuplan_scenario, convert_to_gpudrive_json


def _import_gpudrive_api(repo_root: Path) -> tuple[Any, Any, Any, Any, list[Path]]:
    _install_fake_jaxlib()
    searched = _configure_import_paths(repo_root, include_gpudrive=True)

    try:
        import torch
        import madrona_gpudrive
        from gpudrive.datatypes.observation import LocalEgoState, PartnerObs
        from gpudrive.datatypes.roadgraph import LocalRoadGraphPoints
    except Exception as exc:  # noqa: BLE001
        search_lines = "\n".join(f"- {path}" for path in searched)
        raise ModuleNotFoundError(
            "Failed to import gpudrive/madrona_gpudrive. Set GPUDRIVE_ROOT to the gpudrive repo root or "
            "GPUDRIVE_BUILD_ROOT to the directory containing madrona_gpudrive*.so. "
            f"Searched:\n{search_lines}\nOriginal import error: {exc!r}"
        ) from exc

    return torch, madrona_gpudrive, LocalEgoState, PartnerObs, LocalRoadGraphPoints


def _resolve_log_db_path(nuplan_data_root: Path, log_name: str) -> Path:
    """Resolve a nuPlan db path from either a direct file or a root directory."""
    suffix = log_name if log_name.endswith(".db") else f"{log_name}.db"
    direct = nuplan_data_root / suffix
    if direct.is_file():
        return direct

    matches = list(nuplan_data_root.rglob(suffix))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {suffix} under {nuplan_data_root}. Pass --nuplan-data-root to the db root or split directory."
        )
    if len(matches) > 1:
        LOGGER.warning("Found multiple db matches for %s; using %s", suffix, matches[0])
    return matches[0]


def _ensure_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _ensure_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_ensure_jsonable(item) for item in obj]
    if isinstance(obj, tuple):
        return [_ensure_jsonable(item) for item in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _build_nuplan_scenario(args: argparse.Namespace, repo_root: Path) -> Any:
    _configure_import_paths(repo_root, include_gpudrive=False)
    get_pacifica_parameters, NuPlanScenario, ScenarioExtractionInfo = _import_nuplan_api()

    nuplan_data_root = args.nuplan_data_root.expanduser().resolve()
    nuplan_maps_root = args.nuplan_maps_root.expanduser().resolve()
    log_db_path = _resolve_log_db_path(nuplan_data_root, args.log_name)
    extraction_info = ScenarioExtractionInfo(
        scenario_duration=float(args.scenario_duration),
        subsample_ratio=float(args.subsample_ratio),
    )

    return NuPlanScenario(
        data_root=str(nuplan_data_root),
        log_file_load_path=str(log_db_path),
        initial_lidar_token=args.token,
        initial_lidar_timestamp=int(args.timestamp),
        scenario_type=f"manual_token_eval+{args.token}",
        map_root=str(nuplan_maps_root),
        map_version=args.map_version,
        map_name=args.map_name,
        scenario_extraction_info=extraction_info,
        ego_vehicle_parameters=get_pacifica_parameters(),
    )


def _convert_nuplan_to_gpudrive_json(nuplan_scenario: Any, dataset_version: str) -> tuple[dict[str, Any], Any]:
    convert_nuplan_scenario, convert_to_gpudrive_json = _import_scenariomax_converters()
    unified_scenario = convert_nuplan_scenario(nuplan_scenario, version=dataset_version)
    scenario_json = convert_to_gpudrive_json(unified_scenario)
    if scenario_json is None:
        raise RuntimeError("ScenarioMax returned None while converting to GPUDrive JSON")
    return scenario_json, unified_scenario


def _compute_gpudrive_internal_order(scenario_json: dict[str, Any]) -> list[int]:
    """Mirror gpudrive/src/json_serialization.hpp object ordering."""
    metadata = scenario_json["metadata"]
    objects = scenario_json["objects"]
    sdc_index = int(metadata.get("sdc_track_index", -1))

    tracks_to_predict_indices: set[int] = set()
    for track in metadata.get("tracks_to_predict", []):
        if isinstance(track, dict) and "track_index" in track:
            track_index = int(track["track_index"])
            if 0 <= track_index < len(objects):
                tracks_to_predict_indices.add(track_index)

    objects_of_interest_ids = {int(obj_id) for obj_id in metadata.get("objects_of_interest", [])}

    ordered: list[int] = []
    used: set[int] = set()

    if 0 <= sdc_index < len(objects):
        ordered.append(sdc_index)
        used.add(sdc_index)

    for index, obj in enumerate(objects):
        if index in used:
            continue
        if index in tracks_to_predict_indices:
            ordered.append(index)
            used.add(index)

    for index, obj in enumerate(objects):
        if index in used:
            continue
        obj_id = int(obj.get("id", -1))
        if obj_id in objects_of_interest_ids:
            ordered.append(index)
            used.add(index)

    for index in range(len(objects)):
        if index not in used:
            ordered.append(index)
            used.add(index)

    return ordered


def _extract_obs_components(sim: Any, torch: Any, LocalEgoState: Any, PartnerObs: Any, LocalRoadGraphPoints: Any) -> tuple[Any, Any, Any, Any]:
    ego_state = LocalEgoState.from_tensor(
        self_obs_tensor=sim.self_observation_tensor(),
        backend="torch",
        device="cpu",
    )
    ego_obs = torch.stack(
        [
            ego_state.speed,
            ego_state.vehicle_length,
            ego_state.vehicle_width,
            ego_state.rel_goal_x,
            ego_state.rel_goal_y,
            ego_state.is_collided,
        ],
        dim=-1,
    )

    partner_obs_raw = PartnerObs.from_tensor(
        partner_obs_tensor=sim.partner_observations_tensor(),
        backend="torch",
        device="cpu",
    )
    partner_obs = torch.cat(
        [
            partner_obs_raw.speed,
            partner_obs_raw.rel_pos_x,
            partner_obs_raw.rel_pos_y,
            partner_obs_raw.orientation,
            partner_obs_raw.vehicle_length,
            partner_obs_raw.vehicle_width,
        ],
        dim=-1,
    )

    roadgraph = LocalRoadGraphPoints.from_tensor(
        local_roadgraph_tensor=sim.agent_roadmap_tensor(),
        backend="torch",
        device="cpu",
    )
    roadgraph.one_hot_encode_road_point_types()
    road_obs = torch.cat(
        [
            roadgraph.x.unsqueeze(-1),
            roadgraph.y.unsqueeze(-1),
            roadgraph.segment_length.unsqueeze(-1),
            roadgraph.segment_width.unsqueeze(-1),
            roadgraph.segment_height.unsqueeze(-1),
            roadgraph.orientation.unsqueeze(-1),
            roadgraph.type.float(),
        ],
        dim=-1,
    )

    full_obs = torch.cat(
        [
            ego_obs,
            partner_obs.flatten(start_dim=2),
            road_obs.flatten(start_dim=2),
        ],
        dim=-1,
    )
    return ego_obs, partner_obs, road_obs, full_obs


def _build_sim_manager(
    scenario_json_path: Path,
    exec_mode: str,
    gpu_id: int,
    observation_radius: float,
    polyline_reduction_threshold: float,
    max_controlled_agents: int,
    ignore_non_vehicles: bool,
    madrona_gpudrive: Any,
) -> Any:
    reward_params = madrona_gpudrive.RewardParams()
    reward_params.rewardType = madrona_gpudrive.RewardType.DistanceBased
    reward_params.distanceToGoalThreshold = 1.0
    reward_params.distanceToExpertThreshold = 1.0

    params = madrona_gpudrive.Parameters()
    params.polylineReductionThreshold = float(polyline_reduction_threshold)
    params.observationRadius = float(observation_radius)
    params.collisionBehaviour = madrona_gpudrive.CollisionBehaviour.AgentStop
    params.rewardParams = reward_params
    params.maxNumControlledAgents = int(max_controlled_agents)
    params.IgnoreNonVehicles = bool(ignore_non_vehicles)
    params.isStaticAgentControlled = False

    exec_mode_enum = (
        madrona_gpudrive.madrona.ExecMode.CPU
        if exec_mode == "cpu"
        else madrona_gpudrive.madrona.ExecMode.CUDA
    )

    return madrona_gpudrive.SimManager(
        exec_mode=exec_mode_enum,
        gpu_id=int(gpu_id),
        scenes=[str(scenario_json_path)],
        params=params,
        enable_batch_renderer=False,
        batch_render_view_width=256,
        batch_render_view_height=256,
    )


def _save_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(_ensure_jsonable(summary), file, indent=2)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuplan-data-root", type=Path, required=True, help="Root directory containing nuPlan db files.")
    parser.add_argument("--nuplan-maps-root", type=Path, required=True, help="Root directory containing nuPlan maps.")
    parser.add_argument("--log-name", default=DEFAULT_LOG_NAME, help="nuPlan log name, with or without .db suffix.")
    parser.add_argument("--token", default=DEFAULT_TOKEN, help="Initial lidar token to align with the navsim current frame.")
    parser.add_argument("--timestamp", type=int, default=DEFAULT_TIMESTAMP, help="Initial lidar timestamp in microseconds.")
    parser.add_argument("--map-name", default=DEFAULT_MAP_NAME, help="nuPlan map name.")
    parser.add_argument("--map-version", default=DEFAULT_MAP_VERSION, help="nuPlan map version.")
    parser.add_argument("--scenario-duration", type=float, default=DEFAULT_SCENARIO_DURATION, help="Scenario extraction duration in seconds.")
    parser.add_argument("--subsample-ratio", type=float, default=DEFAULT_SUBSAMPLE_RATIO, help="nuPlan subsample ratio.")
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION, help="ScenarioMax dataset_version stored in the unified scenario metadata.")
    parser.add_argument("--agent-index", type=int, default=None, help="Selected agent index in ScenarioMax JSON object order. Defaults to JSON sdc_track_index.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Defaults to <repo>/tmp/token_obs_export.")
    parser.add_argument("--export-mode", choices=["json", "obs"], default="json", help="json: only export GPUDrive JSON; obs: also run gpudrive and export 2984-dim observations.")
    parser.add_argument("--exec-mode", choices=["cpu", "cuda"], default="cpu", help="GPUDrive execution mode for obs export.")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU id for GPUDrive when exec-mode=cuda.")
    parser.add_argument("--observation-radius", type=float, default=50.0, help="GPUDrive observation radius.")
    parser.add_argument("--polyline-reduction-threshold", type=float, default=0.1, help="GPUDrive polyline reduction threshold.")
    parser.add_argument("--max-controlled-agents", type=int, default=64, help="GPUDrive maxNumControlledAgents parameter.")
    parser.add_argument("--no-ignore-non-vehicles", action="store_true", help="Do not set Parameters.IgnoreNonVehicles=True.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()

    script_path = Path(__file__).resolve()
    repo_root = _find_repo_root(script_path.parent if script_path.is_file() else script_path)

    if args.output_dir is None:
        output_dir = repo_root / "tmp" / "token_obs_export"
    else:
        output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    nuplan_scenario = _build_nuplan_scenario(args, repo_root)
    scenario_json, unified_scenario = _convert_nuplan_to_gpudrive_json(nuplan_scenario, args.dataset_version)

    scenario_json_path = output_dir / f"{unified_scenario.export_file_name}.json"
    with scenario_json_path.open("w", encoding="utf-8") as file:
        json.dump(_ensure_jsonable(scenario_json), file)

    summary: dict[str, Any] = {
        "export_mode": args.export_mode,
        "log_name": args.log_name,
        "token": args.token,
        "timestamp": int(args.timestamp),
        "map_name": args.map_name,
        "map_version": args.map_version,
        "scenario_duration": float(args.scenario_duration),
        "subsample_ratio": float(args.subsample_ratio),
        "dataset_version": args.dataset_version,
        "json_path": str(scenario_json_path),
        "gpudrive_metadata": _ensure_jsonable(scenario_json.get("metadata", {})),
    }

    if args.export_mode == "json":
        summary["notes"] = (
            "Official ScenarioMax GPUDrive JSON export completed. "
            "No madrona_gpudrive or torch import was required."
        )
        _save_summary(output_dir, summary)
        print(json.dumps(summary, indent=2))
        return

    torch, madrona_gpudrive, LocalEgoState, PartnerObs, LocalRoadGraphPoints = _import_gpudrive_api(repo_root)

    sim = _build_sim_manager(
        scenario_json_path=scenario_json_path,
        exec_mode=args.exec_mode,
        gpu_id=args.gpu_id,
        observation_radius=args.observation_radius,
        polyline_reduction_threshold=args.polyline_reduction_threshold,
        max_controlled_agents=args.max_controlled_agents,
        ignore_non_vehicles=not args.no_ignore_non_vehicles,
        madrona_gpudrive=madrona_gpudrive,
    )

    ego_obs, partner_obs, road_obs, full_obs = _extract_obs_components(
        sim=sim,
        torch=torch,
        LocalEgoState=LocalEgoState,
        PartnerObs=PartnerObs,
        LocalRoadGraphPoints=LocalRoadGraphPoints,
    )

    all_agents_obs = full_obs[0].cpu().numpy().astype("float32")
    json_metadata = scenario_json["metadata"]
    json_order = _compute_gpudrive_internal_order(scenario_json)
    json_sdc_track_index = int(json_metadata["sdc_track_index"])
    sim_sdc_agent_index = json_order.index(json_sdc_track_index)
    selected_agent_json_index = int(args.agent_index) if args.agent_index is not None else json_sdc_track_index
    if selected_agent_json_index not in json_order:
        raise ValueError(
            f"Selected JSON object index {selected_agent_json_index} is not present in GPUDrive's internal order"
        )
    selected_agent_sim_index = json_order.index(selected_agent_json_index)

    selected_obs = all_agents_obs[selected_agent_sim_index]
    selected_ego_obs = ego_obs[0, selected_agent_sim_index].cpu().numpy().astype("float32")
    selected_partner_obs = partner_obs[0, selected_agent_sim_index].cpu().numpy().astype("float32")
    selected_road_obs = road_obs[0, selected_agent_sim_index].cpu().numpy().astype("float32")

    selected_obs_path = output_dir / "selected_agent_obs.npy"
    all_agents_obs_path = output_dir / "all_agents_obs.npy"
    components_path = output_dir / "selected_agent_obs_components.npz"
    import numpy as np

    np.save(selected_obs_path, selected_obs)
    np.save(all_agents_obs_path, all_agents_obs)
    np.savez(
        components_path,
        ego_obs=selected_ego_obs,
        partner_obs=selected_partner_obs,
        road_obs=selected_road_obs,
        selected_agent_json_index=np.int32(selected_agent_json_index),
        selected_agent_sim_index=np.int32(selected_agent_sim_index),
        json_sdc_track_index=np.int32(json_sdc_track_index),
        sim_sdc_agent_index=np.int32(sim_sdc_agent_index),
    )

    selected_object = scenario_json["objects"][selected_agent_json_index]
    summary.update(
        {
            "selected_agent_json_index": selected_agent_json_index,
            "selected_agent_sim_index": selected_agent_sim_index,
            "selected_agent_object_id": int(selected_object.get("id", -1)),
            "json_sdc_track_index": json_sdc_track_index,
            "sim_sdc_agent_index": sim_sdc_agent_index,
            "obs_dim": int(selected_obs.shape[0]),
            "ego_dim": int(selected_ego_obs.shape[-1]),
            "partner_dim": int(selected_partner_obs.shape[-2] * selected_partner_obs.shape[-1]),
            "road_dim": int(selected_road_obs.shape[-2] * selected_road_obs.shape[-1]),
            "num_agents": int(all_agents_obs.shape[0]),
            "selected_obs_path": str(selected_obs_path),
            "all_agents_obs_path": str(all_agents_obs_path),
            "components_path": str(components_path),
            "gpudrive_internal_order_first_16": json_order[:16],
        }
    )

    _save_summary(output_dir, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()