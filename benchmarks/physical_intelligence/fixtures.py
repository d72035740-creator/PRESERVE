"""Known analytic fixtures and an adapter for calibrated P0 protocol evidence."""

import json
import random
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.visibility import CalibratedOffer
from preserve.interfaces import CameraViewCandidate
from preserve.perception.depth_advisory import DepthAdvisory
from preserve.schemas import (
    CalibrationEvidence,
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
    SpatialObservation,
    UncertaintyReport,
)
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene, scene_assumption

from .acquisition import BLOCKED, FREE, Episode

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
CLEAR, SOLID, HIDDEN = OccupancyState.FREE, OccupancyState.OCCUPIED, OccupancyState.UNKNOWN


def point(x, y):
    return MetricPoint(x_m=x, y_m=y)


def offer(name, window, cost):
    x0, y0, x1, y1 = window
    p = point((x1 + x0) / 2, (y1 + y0) / 2)
    return AcquisitionOption(
        candidate=CameraViewCandidate(
            candidate_id=name,
            frame_id="site",
            floor_position=p,
            camera_height_m=5,
            target_on_floor=p,
            visibility_score=0,
            rationale="Analytic overhead projection.",
        ),
        usable_probability=1,
        acquisition_cost=cost,
        calibration=CalibratedOffer(
            projection=((10, 0, 0, -10 * x0), (0, 10, 0, -10 * y0), (0, 0, 0, 1)),
            width_px=10 * (x1 - x0) + 2,
            height_px=10 * (y1 - y0) + 2,
        ),
    )


def synthetic_case(index, gate, blocked, missing, alternative):
    name = f"analytic-{index:02d}"
    grid = GridSpec(
        frame_id="site", origin=point(0, 0), resolution_m=1, width_cells=12, height_cells=9
    )
    config = FusionConfig(
        world_id=name,
        floor_plane_id="slab",
        grid=grid,
        scene=StaticScene(
            scene_version=name, valid_from=EPOCH, valid_until=EPOCH + timedelta(hours=1)
        ),
    )
    operation = EquipmentOperation(
        operation_id="move",
        activity_id="delivery",
        frame_id="site",
        start=PoseSE2(position=point(1.5, 4.5), yaw_rad=0),
        goal=PoseSE2(position=point(10.5, 4.5), yaw_rad=0),
        equipment=EquipmentSpec(
            equipment_id="small-trolley",
            footprint=Polygon2D(
                exterior=tuple(
                    point(x, y)
                    for x, y in ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25))
                )
            ),
        ),
    )
    schedule = Schedule(
        schedule_id=name,
        activities=(
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="delivery", name="Move trolley", duration_s=1
                ),
                start_s=0,
            ),
        ),
    )
    offers = {
        "overview": ((0, 6, 12, 9), 1.0),
        "far-region": ((0, 0, 12, 3), 0.75),
        "gate-lower": ((gate - 1, 3, gate + 2, 5), 0.95),
        "gate-upper": ((gate - 1, 4, gate + 2, 6), 0.95),
    }
    if alternative:
        offers["gate-center"] = ((gate - 1, 3, gate + 2, 6), 1.25)
    all_cells = {(r, c) for r in range(9) for c in range(12)}
    hidden = {(r, gate) for r in range(3, 6)} | {(r, c) for r, c in all_cells if r in (0, 1, 7, 8)}

    def obs(camera, visible):
        cells = tuple(
            tuple(
                HIDDEN
                if (r, c) not in visible
                else SOLID
                if r in (2, 6) or (blocked and c == gate and 3 <= r < 6)
                else CLEAR
                for c in range(12)
            )
            for r in range(9)
        )
        evidence = EvidenceReference(
            evidence_id=f"{name}-{camera}",
            source_uri=f"urn:analytic:{name}:{camera}",
            sha256=sha256(json.dumps(cells).encode()).hexdigest(),
            description="Generated analytic sensor mask with no neural inference.",
        )
        uncertainty = UncertaintyReport(assumptions=(GATE_ASSUMPTION, scene_assumption(name)))
        return SpatialObservation(
            observation_id=evidence.evidence_id,
            captured_at=EPOCH,
            frame_id="site",
            image=evidence,
            calibration=CalibrationEvidence(
                calibration_id=evidence.evidence_id,
                frame_id="site",
                floor_plane_id="slab",
                pixel_to_floor_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                evidence=(evidence,),
                uncertainty=uncertainty,
            ),
            floor_occupancy=grid.grid(cells),
            uncertainty=uncertainty,
        )

    def capture(camera):
        (x0, y0, x1, y1), _ = offers[camera]
        visible = {(r, c) for r, c in all_cells if y0 <= r < y1 and x0 <= c < x1}
        if missing and camera == "gate-lower":
            visible -= hidden
        return obs(camera, visible)

    return Episode(
        name,
        "analytic_scenarios",
        config,
        (obs("initial", all_cells - hidden),),
        operation,
        schedule,
        tuple(offer(k, *v) for k, v in offers.items()),
        capture,
    )


def analytic(seed):
    rng = random.Random(seed)
    truths = {}
    episodes = []
    for index in range(24):
        blocked = index % 2 == 1
        case = synthetic_case(index, rng.randint(4, 7), blocked, index % 5 == 0, index % 3 != 0)
        episodes.append(case)
        truths[case.id] = BLOCKED if blocked else FREE
    return episodes, [lambda: truths.copy()]


def from_industrial_trace(path: Path):
    eligible = {"ingest_site_observation", "ingest_registered_depth", "rank_counterfactual_views"}
    rank = None
    initial = None
    config = None
    index = {}
    with path.open() as source:
        while True:
            line = source.readline()
            if not line:
                break
            header, marker, _ = line.partition(', "response": ')
            if not marker:
                raise ValueError("expected P0 protocol JSONL field order")
            event = json.loads(header + "}")
            if event["tool"] not in eligible:
                continue
            args = event["arguments"]
            if event["tool"] == "rank_counterfactual_views" and (
                "native-industrial-active-walls" in args["initial_world_json"]
                and args.get("neural_advisory_json")
            ):
                rank = args
                break
            if event["tool"] == "ingest_site_observation" and (
                "industrial-active-walls" in (args.get("fusion_config_json") or "")
            ):
                initial = args["observation_json"]
                config = args["fusion_config_json"]
    if not rank or not initial or not config:
        raise ValueError("missing P0 calibrated industrial episode with initial advisory")
    with path.open() as source:
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            header, marker, _ = line.partition(', "response": ')
            if not marker:
                raise ValueError("expected P0 protocol JSONL field order")
            event = json.loads(header + "}")
            if event["tool"] != "ingest_registered_depth":
                continue
            request = json.loads(event["arguments"]["input_json"])["config"]
            id_ = request["observation_id"]
            if (
                id_.startswith("scene_06_resolving_observation__")
                and request["floor_band_m"] == 0.1
            ):
                index[id_.split("__", 1)[1]] = offset

    def capture(name):
        with path.open() as source:
            source.seek(index[name])
            row = json.loads(source.readline())
        return SpatialObservation.model_validate_json(json.dumps(row["response"]["observation"]))

    def label():
        data = json.loads(path.with_name("native-evaluation.json").read_bytes())
        reference = next(
            x["development_label"]
            for x in data["comparison"]
            if x["scene"] == "scene_06_resolving_observation"
        )
        return {"p0-industrial": reference}

    offers = tuple(
        AcquisitionOption.model_validate_json(json.dumps(v))
        for v in json.loads(rank["available_views_json"])
    )
    if any(item.candidate.candidate_id not in index for item in offers):
        raise ValueError("P0 trace must contain measured captures for every declared offer")
    (operation,) = tuple(
        EquipmentOperation.model_validate_json(json.dumps(x))
        for x in json.loads(rank["operations_json"])
    )
    return [
        Episode(
            "p0-industrial",
            "p0_conditional_development",
            FusionConfig.model_validate_json(config),
            tuple(
                SpatialObservation.model_validate_json(json.dumps(x)) for x in json.loads(initial)
            ),
            operation,
            Schedule.model_validate_json(rank["schedule_json"]),
            offers,
            capture,
            DepthAdvisory.model_validate_json(rank["neural_advisory_json"]),
            planning_timeout=8,
        )
    ], label
