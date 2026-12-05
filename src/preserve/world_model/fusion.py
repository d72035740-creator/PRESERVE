"""Fuse spatial observations with conservative metric coverage and conflict handling."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import ceil, floor

from preserve.schemas import (
    EvidenceReference,
    MetricGrid,
    OccupancyState,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Identifier

from .evidence import UNGATED_DETAIL, legacy_visual_evidence
from .grid import GridSpec, runs
from .scene import StaticScene, scene_assumption


class FusionConfig(Contract):
    world_id: Identifier
    floor_plane_id: Identifier
    grid: GridSpec
    scene: StaticScene


@dataclass(frozen=True)
class CellSources:
    free: tuple[str, ...]
    occupied: tuple[str, ...]
    inherited: bool


@dataclass(frozen=True)
class FusionResult:
    world: SpatialWorldState
    sources: tuple[tuple[CellSources, ...], ...]
    input_unknown_area_m2: tuple[tuple[str, float], ...]
    unknown_area_m2: float
    conflict_cells: int


def _overlap_axis(
    target_origin: float,
    target_step: float,
    target_count: int,
    source_origin: float,
    source_step: float,
) -> tuple[tuple[int, int], ...]:
    # Treat stored decimal grid parameters exactly. An epsilon-based snap can erase
    # a real occupied sliver or a gap just outside the observed area.
    start = (Fraction(str(target_origin)) - Fraction(str(source_origin))) / Fraction(
        str(source_step)
    )
    step = Fraction(str(target_step)) / Fraction(str(source_step))
    return tuple(
        (floor(start + i * step), ceil(start + (i + 1) * step)) for i in range(target_count)
    )


def _unknown_spans(
    grid: MetricGrid,
    regions: tuple[str, ...],
) -> dict[tuple[int, int], str]:
    labels = {}
    for region in regions:
        reason, _, span = region.partition(":")
        if reason not in ("conflict", "inferred-footprint"):
            continue
        try:
            row, start, stop = map(int, span.split(":"))
        except ValueError as error:
            raise ValueError(f"invalid blocking unknown span: {region}") from error
        if (
            not 0 <= row < grid.height_cells
            or not 0 <= start < stop <= grid.width_cells
            or any(grid.cells[row][col] is not OccupancyState.UNKNOWN for col in range(start, stop))
        ):
            raise ValueError("blocking unknown spans must identify unknown cells in the grid")
        for col in range(start, stop):
            if reason == "conflict" or (row, col) not in labels:
                labels[row, col] = reason
    return labels


@dataclass(frozen=True)
class _Overlay:
    grid: MetricGrid
    columns: tuple[tuple[int, int], ...]
    rows: tuple[tuple[int, int], ...]
    blocking_unknown: dict[tuple[int, int], str]

    @classmethod
    def prepare(cls, target: GridSpec, grid: MetricGrid, regions: tuple[str, ...]) -> "_Overlay":
        return cls(
            grid,
            _overlap_axis(
                target.origin.x_m,
                target.resolution_m,
                target.width_cells,
                grid.origin.x_m,
                grid.resolution_m,
            ),
            _overlap_axis(
                target.origin.y_m,
                target.resolution_m,
                target.height_cells,
                grid.origin.y_m,
                grid.resolution_m,
            ),
            _unknown_spans(grid, regions),
        )

    def support(self, row: int, col: int) -> tuple[bool, bool, bool, bool]:
        left, right = self.columns[col]
        bottom, top = self.rows[row]
        grid = self.grid
        free = 0 <= left < right <= grid.width_cells and 0 <= bottom < top <= grid.height_cells
        occupied = inferred = conflict = False
        for y in range(max(0, bottom), min(top, grid.height_cells)):
            for x in range(max(0, left), min(right, grid.width_cells)):
                state = grid.cells[y][x]
                free &= state is OccupancyState.FREE
                occupied |= state is OccupancyState.OCCUPIED
                unknown = self.blocking_unknown.get((y, x))
                inferred |= unknown == "inferred-footprint"
                conflict |= unknown == "conflict"
        return free, occupied, inferred, conflict


def _observation_reference_id(observation_id: str) -> str:
    return "observation:" + sha256(observation_id.encode()).hexdigest()


def _reference_union(references: list[EvidenceReference]) -> tuple[EvidenceReference, ...]:
    indexed: dict[str, EvidenceReference] = {}
    for reference in references:
        if reference.evidence_id in indexed and indexed[reference.evidence_id] != reference:
            raise ValueError(f"evidence ID reused with different metadata: {reference.evidence_id}")
        indexed[reference.evidence_id] = reference
    return tuple(indexed.values())


class ConservativeFusion:
    """Implement ObservationFusion for a fixed site frame, plane and output lattice."""

    def __init__(self, config: FusionConfig) -> None:
        self.config = config

    def fuse(
        self, observations: tuple[SpatialObservation, ...], prior: SpatialWorldState | None = None
    ) -> SpatialWorldState:
        return self.fuse_detailed(observations, prior).world

    def fuse_detailed(
        self, observations: tuple[SpatialObservation, ...], prior: SpatialWorldState | None = None
    ) -> FusionResult:
        config = self.config
        spec = config.grid
        plane_token = f"Floor plane: {config.floor_plane_id}."
        if prior is not None and (
            prior.world_id != config.scene.qualify_world_id(config.world_id)
            or GridSpec.from_grid(prior.occupancy) != spec
            or plane_token not in prior.assumptions
            or scene_assumption(config.scene.scene_version) not in prior.assumptions
            or config.scene.window_assumption not in prior.assumptions
        ):
            raise ValueError(
                "prior must belong to this world, grid, calibration plane and static scene window"
            )
        if prior is not None and legacy_visual_evidence(prior.uncertainty):
            raise ValueError(UNGATED_DETAIL)
        previous = {} if prior is None else {ref.evidence_id: ref.sha256 for ref in prior.evidence}
        previous_ids = set(prior.observation_ids) if prior else set()
        unique: dict[str, SpatialObservation] = {}
        for observation in observations:
            if legacy_visual_evidence(observation.uncertainty):
                raise ValueError(UNGATED_DETAIL)
            calibration = observation.calibration
            if observation.frame_id != spec.frame_id or (
                calibration is not None and calibration.floor_plane_id != config.floor_plane_id
            ):
                raise ValueError("observations must use the same metric frame and floor plane")
            config.scene.validate_observation(observation)
            digest = sha256(observation.model_dump_json().encode()).hexdigest()
            if observation.observation_id in previous_ids:
                if previous.get(_observation_reference_id(observation.observation_id)) != digest:
                    raise ValueError("previous observation ID reused with different content")
                continue
            existing = unique.setdefault(observation.observation_id, observation)
            if existing != observation:
                raise ValueError("observation ID reused with different content")
        new = tuple(unique[key] for key in sorted(unique))
        if not new and prior is None:
            raise ValueError("fusion requires observations or a previous fused state")
        previous_unknown = (
            _unknown_spans(prior.occupancy, prior.uncertainty.unknown_region_ids) if prior else {}
        )
        overlays = tuple(
            (
                obs.observation_id,
                _Overlay.prepare(spec, obs.floor_occupancy, obs.uncertainty.unknown_region_ids)
                if obs.floor_occupancy
                else None,
            )
            for obs in new
        )
        sources = []
        cells = []
        reasons = []
        unknown_counts = {obs.observation_id: 0 for obs in new}
        for row in range(spec.height_cells):
            source_row = []
            cell_row = []
            reason_row = []
            for col in range(spec.width_cells):
                free = []
                occupied = []
                earlier_unknown = previous_unknown.get((row, col))
                inferred = earlier_unknown == "inferred-footprint"
                conflict = earlier_unknown == "conflict"
                for obs_id, overlay in overlays:
                    support = overlay.support(row, col) if overlay else (False, False, False, False)
                    if support[0]:
                        free.append(obs_id)
                    if support[1]:
                        occupied.append(obs_id)
                    inferred |= support[2]
                    conflict |= support[3]
                    if not (support[0] or support[1]):
                        unknown_counts[obs_id] += 1
                inherited = prior.occupancy.cells[row][col] if prior else OccupancyState.UNKNOWN
                seen_free = bool(free) or inherited is OccupancyState.FREE
                seen_occupied = bool(occupied) or inherited is OccupancyState.OCCUPIED
                conflict |= seen_free and (seen_occupied or inferred)
                label, reason = _resolve(seen_free, seen_occupied, inferred, conflict)
                source_row.append(
                    CellSources(
                        tuple(free),
                        tuple(occupied),
                        inherited is not OccupancyState.UNKNOWN or earlier_unknown is not None,
                    )
                )
                cell_row.append(label)
                reason_row.append(reason)
            sources.append(tuple(source_row))
            cells.append(tuple(cell_row))
            reasons.append(tuple(reason_row))
        unknown = runs(tuple(reasons))
        world = (
            self._world(
                new, prior, tuple(cells), tuple(run.region_id for run in unknown), plane_token
            )
            if new
            else prior
        )
        assert world is not None
        return FusionResult(
            world,
            tuple(sources),
            tuple((key, count * spec.cell_area_m2) for key, count in unknown_counts.items()),
            sum(run.stop_col - run.start_col for run in unknown) * spec.cell_area_m2,
            sum(run.stop_col - run.start_col for run in unknown if run.reason == "conflict"),
        )

    def _world(
        self,
        observations: tuple[SpatialObservation, ...],
        prior: SpatialWorldState | None,
        cells: tuple[tuple[OccupancyState, ...], ...],
        regions: tuple[str, ...],
        plane_token: str,
    ) -> SpatialWorldState:
        assumptions = (
            plane_token,
            scene_assumption(self.config.scene.scene_version),
            self.config.scene.window_assumption,
            "Inputs share a static scene and registered metric floor coordinates.",
            "Conflicting free and occupied evidence stays unknown across revisions.",
            "Metric error is the worst supplied empirical result and has no verified bound.",
        )
        references = list(prior.evidence) if prior else []
        reports = [prior.uncertainty] if prior else []
        for observation in observations:
            digest = sha256(observation.model_dump_json().encode()).hexdigest()
            references.extend((observation.image, *observation.uncertainty.evidence))
            if observation.calibration is not None:
                references.extend(observation.calibration.evidence)
            references.append(
                EvidenceReference(
                    evidence_id=_observation_reference_id(observation.observation_id),
                    source_uri=observation.image.source_uri,
                    sha256=digest,
                    description=f"Observation JSON digest for {observation.observation_id}.",
                )
            )
            reports.append(observation.uncertainty)
        evidence = _reference_union(references)
        empirical = max(
            (r for r in reports if r.empirical_error_m is not None),
            key=lambda r: r.empirical_error_m or 0.0,
            default=None,
        )
        return SpatialWorldState(
            world_id=self.config.scene.qualify_world_id(self.config.world_id),
            version=prior.version + 1 if prior else 1,
            occupancy=self.config.grid.grid(cells),
            obstacles=prior.obstacles if prior else (),
            observation_ids=(
                *(prior.observation_ids if prior else ()),
                *(obs.observation_id for obs in observations),
            ),
            evidence=evidence,
            assumptions=assumptions,
            uncertainty=UncertaintyReport(
                assumptions=tuple(
                    dict.fromkeys((*assumptions, *(a for r in reports for a in r.assumptions)))
                ),
                unknown_region_ids=regions,
                empirical_error_m=empirical.empirical_error_m if empirical else None,
                sample_count=empirical.sample_count if empirical else None,
                evidence=empirical.evidence if empirical else (),
            ),
        )


def _resolve(
    free: bool,
    occupied: bool,
    inferred: bool,
    conflict: bool,
) -> tuple[OccupancyState, str]:
    if conflict:
        return OccupancyState.UNKNOWN, "conflict"
    if occupied:
        return OccupancyState.OCCUPIED, ""
    if free:
        return OccupancyState.FREE, ""
    return OccupancyState.UNKNOWN, "inferred-footprint" if inferred else "no-decisive-evidence"
