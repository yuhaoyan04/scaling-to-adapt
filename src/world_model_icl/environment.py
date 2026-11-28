"""Deterministic MechanismGrid environment used only by data/evaluation code.

The learner never receives ``MechanismRule`` objects. It sees only rendered
observations, public action identifiers, and observed successor frames.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
import math
import os
from typing import Iterable

import numpy as np


HEIGHT = WIDTH = 15
IMAGE_SIZE = 64
CELL_SIZE = 4
IMAGE_MARGIN = (IMAGE_SIZE - HEIGHT * CELL_SIZE) // 2
NUM_ACTIONS = 5
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))

# Public RGB palette. These are renderer details rather than semantic model
# channels: the learner receives only the final three-channel raster image.
FLOOR_RGB = np.asarray((232, 229, 218), dtype=np.uint8)
WALL_RGB = np.asarray((38, 45, 58), dtype=np.uint8)
GRID_RGB = np.asarray((190, 188, 181), dtype=np.uint8)
AGENT_RGB = np.asarray((42, 105, 210), dtype=np.uint8)
KEY_RGB = (
    np.asarray((250, 184, 35), dtype=np.uint8),
    np.asarray((176, 103, 210), dtype=np.uint8),
)
CLOSED_DOOR_RGB = (
    np.asarray((196, 55, 48), dtype=np.uint8),
    np.asarray((155, 65, 142), dtype=np.uint8),
)
OPEN_DOOR_RGB = np.asarray((54, 150, 92), dtype=np.uint8)


@dataclass(frozen=True)
class ContinuousRectangle:
    """Axis-aligned public obstacle in normalized image coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not (0 < self.x0 < self.x1 < 1 and 0 < self.y0 < self.y1 < 1):
            raise ValueError("continuous obstacle must lie strictly inside [0,1]^2")


@dataclass(frozen=True)
class ContinuousLayout:
    """Public continuous 2-D scene; hidden coordinates never enter learner arrays."""

    obstacles: tuple[ContinuousRectangle, ...]
    agent_radius: float = 0.025
    step_size: float = 0.065
    goal_radius: float = 0.055

    def __post_init__(self) -> None:
        if not 0 < self.agent_radius < self.goal_radius < 0.15:
            raise ValueError("invalid continuous agent/goal radius")
        if not 0 < self.step_size < 0.25:
            raise ValueError("invalid continuous step size")


@dataclass(frozen=True)
class ContinuousRule:
    """One fully observed first-order actuator, drift, and spatial field."""

    rotation_degrees: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    drift_x: float = 0.0
    drift_y: float = 0.0
    field_rotation_degrees: float = 0.0
    field_drift_x: float = 0.0
    field_drift_y: float = 0.0

    def __post_init__(self) -> None:
        if not 0.35 <= self.scale_x <= 1.4 or not 0.35 <= self.scale_y <= 1.4:
            raise ValueError("continuous actuator scales must be in [0.35,1.4]")
        if math.hypot(self.drift_x, self.drift_y) > 0.35:
            raise ValueError("continuous drift is too large")
        if math.hypot(self.field_drift_x, self.field_drift_y) > 0.35:
            raise ValueError("continuous field drift is too large")


@dataclass(frozen=True)
class DMControlEnvironment:
    """Registered public dm_control task with a hidden evaluator state."""

    domain: str
    task: str
    camera_id: int
    action_repeat: int
    target_xy: tuple[float, float]
    target_radius: float
    observation_history_frames: int = 2
    camera_crop_zoom: float = 1.0

    def __post_init__(self) -> None:
        valid_tasks = {
            "point_mass": "easy", "reacher": "easy", "pendulum": "swingup",
        }
        if valid_tasks.get(self.domain) != self.task:
            raise ValueError("unsupported dm_control task")
        if self.camera_id < 0 or self.action_repeat < 1:
            raise ValueError("invalid dm_control camera or action repeat")
        if self.observation_history_frames != 2:
            raise ValueError("dm_control observations require two public frames")
        if not 1.0 <= self.camera_crop_zoom <= 2.0:
            raise ValueError("dm_control camera crop zoom must be in [1,2]")

    @property
    def action_dim(self) -> int:
        return 1 if self.domain == "pendulum" else 2

    @property
    def state_dim(self) -> int:
        return 2 if self.domain == "pendulum" else 4


@dataclass(frozen=True)
class DMControlState:
    """Two consecutive simulator states represented only through RGB to learners."""

    previous: tuple[float, ...]
    current: tuple[float, ...]
    step: int = 0

    def __post_init__(self) -> None:
        if (len(self.previous) not in (2, 4)
                or len(self.current) != len(self.previous) or self.step < 0):
            raise ValueError("invalid dm_control temporal state")


@dataclass(frozen=True)
class DMControlRule:
    """Evaluator-only actuator and damping factors for dm_control."""

    action_rotation_degrees: float = 0.0
    actuator_gain: float = 1.0
    joint_damping_scale: float = 1.0
    switch_step: int | None = None
    switched_action_rotation_degrees: float | None = None
    switched_actuator_gain: float | None = None

    def __post_init__(self) -> None:
        if not 0.4 <= abs(self.actuator_gain) <= 4.0:
            raise ValueError("dm_control actuator gain magnitude is outside [0.4,4.0]")
        if not 0.4 <= self.joint_damping_scale <= 1.6:
            raise ValueError("dm_control damping scale is outside [0.4,1.6]")
        if self.switch_step is not None and self.switch_step < 1:
            raise ValueError("dm_control switch step must be positive")

    def active(self, step: int) -> tuple[float, float, float]:
        switched = self.switch_step is not None and step >= self.switch_step
        rotation = (
            self.switched_action_rotation_degrees
            if switched and self.switched_action_rotation_degrees is not None
            else self.action_rotation_degrees
        )
        gain = (
            self.switched_actuator_gain
            if switched and self.switched_actuator_gain is not None
            else self.actuator_gain
        )
        return float(rotation), float(gain), float(self.joint_damping_scale)


def dm_control_rule_from_name(name: str) -> DMControlRule:
    """Parse registered rule names without exposing them to the learner."""
    values: dict[str, float | int | None] = {
        "action_rotation_degrees": 0.0,
        "actuator_gain": 1.0,
        "joint_damping_scale": 1.0,
        "switch_step": None,
        "switched_action_rotation_degrees": None,
        "switched_actuator_gain": None,
    }

    def signed_tenths(token: str) -> float:
        sign = -1.0 if token.startswith("m") else 1.0 if token.startswith("p") else None
        if sign is None or not token[1:].isdigit():
            raise ValueError(f"invalid signed-tenths token {token!r}")
        return sign * int(token[1:]) / 10.0

    def signed_hundredths(token: str) -> float:
        sign = -1.0 if token.startswith("m") else 1.0 if token.startswith("p") else None
        if sign is None or not token[1:].isdigit():
            raise ValueError(f"invalid signed-hundredths token {token!r}")
        return sign * int(token[1:]) / 100.0

    for token in name.split("+"):
        if token == "identity":
            continue
        if token.startswith("rot_"):
            values["action_rotation_degrees"] = signed_tenths(token[4:])
        elif token.startswith("gain_"):
            raw = token[5:]
            if raw.startswith(("m", "p")):
                values["actuator_gain"] = signed_hundredths(raw)
            elif raw.isdigit():
                values["actuator_gain"] = int(raw) / 100.0
            else:
                raise ValueError(f"invalid actuator gain {token!r}")
        elif token.startswith("damp_"):
            raw = token[5:]
            if not raw.isdigit():
                raise ValueError(f"invalid damping scale {token!r}")
            values["joint_damping_scale"] = int(raw) / 100.0
        elif token.startswith("switch"):
            prefix, separator, transition = token.partition("_")
            raw_step = prefix[6:]
            if not separator or not raw_step.isdigit() or "_to_" not in transition:
                raise ValueError(f"invalid switch rule {token!r}")
            before, after = transition.split("_to_", 1)
            values["switch_step"] = int(raw_step)
            if before.startswith("rot_") and after.startswith("rot_"):
                values["action_rotation_degrees"] = signed_tenths(before[4:])
                values["switched_action_rotation_degrees"] = signed_tenths(after[4:])
            elif before.startswith("gain_") and after.startswith("gain_"):
                values["actuator_gain"] = int(before[5:]) / 100.0
                values["switched_actuator_gain"] = int(after[5:]) / 100.0
            else:
                raise ValueError(f"unsupported switch factor {token!r}")
        else:
            raise ValueError(f"unknown dm_control rule token {token!r}")
    return DMControlRule(**values)


def continuous_rule_from_name(name: str) -> ContinuousRule:
    """Parse registered, human-readable continuous mechanism factors."""
    values = {
        "rotation_degrees": 0.0, "scale_x": 1.0, "scale_y": 1.0,
        "drift_x": 0.0, "drift_y": 0.0,
        "field_rotation_degrees": 0.0,
        "field_drift_x": 0.0, "field_drift_y": 0.0,
    }

    def signed_degrees(token: str, prefix: str) -> float:
        suffix = token[len(prefix):]
        sign = 1.0 if suffix.startswith("p") else -1.0 if suffix.startswith("m") else None
        if sign is None or not suffix[1:].isdigit():
            raise ValueError(f"invalid continuous rotation token {token!r}")
        return sign * float(suffix[1:])

    def directional(token: str, prefix: str) -> tuple[float, float]:
        suffix = token[len(prefix):]
        direction, separator, magnitude = suffix.partition("_")
        if not separator or direction not in "nsew" or not magnitude.isdigit():
            raise ValueError(f"invalid continuous drift token {token!r}")
        value = float(magnitude) / 1000.0
        return {
            "n": (0.0, -value), "s": (0.0, value),
            "e": (value, 0.0), "w": (-value, 0.0),
        }[direction]

    for token in name.split("+"):
        if token == "identity":
            continue
        if token.startswith("rot_"):
            if values["rotation_degrees"]:
                raise ValueError("continuous rule contains two global rotations")
            values["rotation_degrees"] = signed_degrees(token, "rot_")
        elif token.startswith("scale_x_") or token.startswith("scale_y_"):
            axis = token[6]
            raw = token[8:]
            if not raw.isdigit():
                raise ValueError(f"invalid continuous scale token {token!r}")
            values[f"scale_{axis}"] = float(raw) / 100.0
        elif token.startswith("drift_"):
            values["drift_x"], values["drift_y"] = directional(token, "drift_")
        elif token.startswith("field_rot_"):
            values["field_rotation_degrees"] = signed_degrees(token, "field_rot_")
        elif token.startswith("field_drift_"):
            values["field_drift_x"], values["field_drift_y"] = directional(
                token, "field_drift_",
            )
        else:
            raise ValueError(f"unknown continuous mechanism token {token!r}")
    return ContinuousRule(**values)


def _expanded_rectangle(
    rectangle: ContinuousRectangle, radius: float,
) -> tuple[float, float, float, float]:
    return (
        rectangle.x0 - radius, rectangle.y0 - radius,
        rectangle.x1 + radius, rectangle.y1 + radius,
    )


def continuous_free(layout: ContinuousLayout, state: tuple[float, float]) -> bool:
    x, y = map(float, state)
    radius = layout.agent_radius
    if not radius <= x <= 1 - radius or not radius <= y <= 1 - radius:
        return False
    return not any(
        x0 <= x <= x1 and y0 <= y <= y1
        for x0, y0, x1, y1 in (
            _expanded_rectangle(rectangle, radius)
            for rectangle in layout.obstacles
        )
    )


def continuous_free_position(
    layout: ContinuousLayout, rng: np.random.Generator,
) -> tuple[float, float]:
    for _ in range(10_000):
        state = tuple(map(float, rng.uniform(
            layout.agent_radius, 1 - layout.agent_radius, size=2,
        )))
        if continuous_free(layout, state):
            return state
    raise RuntimeError("could not sample a free continuous state")


def _continuous_lattice_connected(layout: ContinuousLayout, size: int = 31) -> bool:
    values = np.linspace(layout.agent_radius, 1 - layout.agent_radius, size)
    mask = np.asarray([
        [continuous_free(layout, (float(x), float(y))) for x in values]
        for y in values
    ], dtype=np.bool_)
    cells = np.argwhere(mask)
    if not len(cells):
        return False
    start = tuple(map(int, cells[0]))
    seen = {start}
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        for dr, dc in DELTAS[:4]:
            candidate = row + dr, column + dc
            if (0 <= candidate[0] < size and 0 <= candidate[1] < size
                    and mask[candidate] and candidate not in seen):
                seen.add(candidate)
                queue.append(candidate)
    return len(seen) == int(mask.sum())


def continuous_layout(
    seed: int, obstacle_count: int = 5, *,
    agent_radius: float = 0.025, step_size: float = 0.065,
    goal_radius: float = 0.055,
) -> ContinuousLayout:
    """Generate diverse connected rectangle scenes without a public grid state."""
    if not 1 <= obstacle_count <= 12:
        raise ValueError("continuous obstacle count must be in [1,12]")
    rng = np.random.default_rng(seed)
    # Keep a two-pixel center-space corridor after accounting for the agent
    # radius on both obstacle faces.  Smaller geometric slits cannot be
    # represented faithfully by the registered 64x64 public observation.
    obstacle_clearance = 2 * agent_radius + 2 / (IMAGE_SIZE - 1)
    for _ in range(256):
        obstacles = []
        for _ in range(obstacle_count):
            width, height = rng.uniform(0.07, 0.18, size=2)
            x0 = float(rng.uniform(0.06, 0.94 - width))
            y0 = float(rng.uniform(0.06, 0.94 - height))
            candidate = ContinuousRectangle(x0, y0, x0 + float(width), y0 + float(height))
            if any(
                not (candidate.x1 + obstacle_clearance < other.x0
                     or other.x1 + obstacle_clearance < candidate.x0
                     or candidate.y1 + obstacle_clearance < other.y0
                     or other.y1 + obstacle_clearance < candidate.y0)
                for other in obstacles
            ):
                continue
            obstacles.append(candidate)
        if len(obstacles) != obstacle_count:
            continue
        layout = ContinuousLayout(
            tuple(obstacles), agent_radius, step_size, goal_radius,
        )
        if _continuous_lattice_connected(layout):
            return layout
    raise RuntimeError("could not generate connected continuous layout")


def render_continuous_observation(
    layout: ContinuousLayout, state: tuple[float, float],
) -> np.ndarray:
    if not continuous_free(layout, state):
        raise ValueError("continuous state is outside public free space")
    image = np.broadcast_to(FLOOR_RGB, (IMAGE_SIZE, IMAGE_SIZE, 3)).copy()
    for rectangle in layout.obstacles:
        x0 = max(0, int(math.floor(rectangle.x0 * IMAGE_SIZE)))
        x1 = min(IMAGE_SIZE, int(math.ceil(rectangle.x1 * IMAGE_SIZE)))
        y0 = max(0, int(math.floor(rectangle.y0 * IMAGE_SIZE)))
        y1 = min(IMAGE_SIZE, int(math.ceil(rectangle.y1 * IMAGE_SIZE)))
        image[y0:y1, x0:x1] = WALL_RGB
    x, y = state
    cx = int(round(x * (IMAGE_SIZE - 1)))
    cy = int(round(y * (IMAGE_SIZE - 1)))
    radius = max(1, int(round(layout.agent_radius * IMAGE_SIZE)))
    yy, xx = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2] = AGENT_RGB
    return np.moveaxis(image, -1, 0)


@lru_cache(maxsize=4096)
def _continuous_free_pixel_centers(
    layout: ContinuousLayout,
) -> tuple[tuple[float, float], ...]:
    return tuple(
        (column / (IMAGE_SIZE - 1), row / (IMAGE_SIZE - 1))
        for row in range(IMAGE_SIZE)
        for column in range(IMAGE_SIZE)
        if continuous_free(
            layout,
            (column / (IMAGE_SIZE - 1), row / (IMAGE_SIZE - 1)),
        )
    )


def decode_continuous_state(
    observation: np.ndarray, layout: ContinuousLayout | None = None,
) -> tuple[float, float]:
    if observation.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("expected public RGB observation [3,64,64]")
    image = np.moveaxis(observation, 0, -1)
    pixels = np.argwhere(np.all(image == AGENT_RGB, axis=-1))
    if not len(pixels):
        raise ValueError("public observation has no visible continuous agent")
    y, x = pixels.mean(axis=0)
    decoded = float(x / (IMAGE_SIZE - 1)), float(y / (IMAGE_SIZE - 1))
    if layout is None or continuous_free(layout, decoded):
        return decoded
    # Raster quantization can move a center by at most half a pixel toward an
    # expanded obstacle boundary.  Decode to the closest feasible public pixel
    # center; this evaluator operation never enters learner arrays or planning.
    candidates = _continuous_free_pixel_centers(layout)
    return min(candidates, key=lambda state: math.dist(state, decoded))


def _rotate_vector(vector: np.ndarray, degrees: float) -> np.ndarray:
    angle = math.radians(float(degrees))
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.asarray((
        cosine * vector[0] - sine * vector[1],
        sine * vector[0] + cosine * vector[1],
    ), dtype=np.float64)


def continuous_transition(
    layout: ContinuousLayout, state: tuple[float, float],
    action: np.ndarray | tuple[float, float], rule: ContinuousRule,
) -> tuple[float, float]:
    value = np.asarray(action, dtype=np.float64)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError("continuous action must be a finite length-2 vector")
    value = np.clip(value, -1.0, 1.0)
    norm = np.linalg.norm(value)
    if norm > 1:
        value /= norm
    value = np.asarray((value[0] * rule.scale_x, value[1] * rule.scale_y))
    value = _rotate_vector(value, rule.rotation_degrees)
    value += np.asarray((rule.drift_x, rule.drift_y))
    if state[0] >= 0.5:
        value = _rotate_vector(value, rule.field_rotation_degrees)
        value += np.asarray((rule.field_drift_x, rule.field_drift_y))
    displacement = layout.step_size * value
    substeps = max(1, int(math.ceil(np.linalg.norm(displacement) / 0.004)))
    position = np.asarray(state, dtype=np.float64)
    increment = displacement / substeps
    for _ in range(substeps):
        candidate = position + increment
        if not continuous_free(layout, tuple(candidate)):
            break
        position = candidate
    return float(position[0]), float(position[1])


def _continuous_segment_clear(
    layout: ContinuousLayout, left: tuple[float, float],
    right: tuple[float, float],
) -> bool:
    if not continuous_free(layout, left) or not continuous_free(layout, right):
        return False
    dx, dy = right[0] - left[0], right[1] - left[1]
    for rectangle in layout.obstacles:
        bounds = _expanded_rectangle(rectangle, layout.agent_radius)
        lower, upper = 0.0, 1.0
        intersects = True
        for origin, delta, minimum, maximum in (
            (left[0], dx, bounds[0], bounds[2]),
            (left[1], dy, bounds[1], bounds[3]),
        ):
            if abs(delta) < 1e-15:
                if origin < minimum or origin > maximum:
                    intersects = False
                    break
                continue
            entry, exit_ = (
                (minimum - origin) / delta,
                (maximum - origin) / delta,
            )
            if entry > exit_:
                entry, exit_ = exit_, entry
            lower, upper = max(lower, entry), min(upper, exit_)
            if lower > upper:
                intersects = False
                break
        if intersects and upper >= 0.0 and lower <= 1.0:
            return False
    return True


@lru_cache(maxsize=4096)
def _continuous_visibility_core(
    layout: ContinuousLayout,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, ...], ...]]:
    """Cache the obstacle-only part of the evaluator visibility graph."""
    epsilon = 0.002
    vertices = []
    for rectangle in layout.obstacles:
        x0, y0, x1, y1 = _expanded_rectangle(
            rectangle, layout.agent_radius,
        )
        for point in (
            (x0 - epsilon, y0 - epsilon), (x0 - epsilon, y1 + epsilon),
            (x1 + epsilon, y0 - epsilon), (x1 + epsilon, y1 + epsilon),
        ):
            if continuous_free(layout, point):
                vertices.append(point)
    count = len(vertices)
    distances = [[float("inf")] * count for _ in range(count)]
    for left in range(count):
        distances[left][left] = 0.0
        for right in range(left + 1, count):
            if _continuous_segment_clear(
                layout, vertices[left], vertices[right],
            ):
                value = math.dist(vertices[left], vertices[right])
                distances[left][right] = distances[right][left] = value
    for middle in range(count):
        for left in range(count):
            through = distances[left][middle]
            if not math.isfinite(through):
                continue
            for right in range(count):
                candidate = through + distances[middle][right]
                if candidate < distances[left][right]:
                    distances[left][right] = candidate
    return tuple(vertices), tuple(tuple(row) for row in distances)


def continuous_shortest_path_distance(
    layout: ContinuousLayout, start: tuple[float, float],
    goal: tuple[float, float],
) -> float:
    """Evaluator/source-label-only visibility graph distance in free space."""
    if not continuous_free(layout, start) or not continuous_free(layout, goal):
        raise ValueError("continuous path endpoints must be free")
    if _continuous_segment_clear(layout, start, goal):
        return math.dist(start, goal)
    vertices, core = _continuous_visibility_core(layout)
    from_start = [
        math.dist(start, vertex)
        if _continuous_segment_clear(layout, start, vertex) else float("inf")
        for vertex in vertices
    ]
    to_goal = [
        math.dist(vertex, goal)
        if _continuous_segment_clear(layout, vertex, goal) else float("inf")
        for vertex in vertices
    ]
    best = min(
        from_start[left] + core[left][right] + to_goal[right]
        for left in range(len(vertices))
        for right in range(len(vertices))
    )
    if not math.isfinite(best):
        raise ValueError("continuous goal is unreachable")
    return best


def continuous_shortest_path(
    layout: ContinuousLayout, start: tuple[float, float],
    goal: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """Return evaluator-only visibility waypoints through continuous geometry."""
    if not continuous_free(layout, start) or not continuous_free(layout, goal):
        raise ValueError("continuous path endpoints must be free")
    vertices, _ = _continuous_visibility_core(layout)
    nodes = [tuple(map(float, start)), tuple(map(float, goal)), *vertices]
    graph = [[] for _ in nodes]
    for left in range(len(nodes)):
        for right in range(left + 1, len(nodes)):
            if _continuous_segment_clear(layout, nodes[left], nodes[right]):
                cost = math.dist(nodes[left], nodes[right])
                graph[left].append((right, cost))
                graph[right].append((left, cost))
    distance = [float("inf")] * len(nodes)
    parent: list[int | None] = [None] * len(nodes)
    distance[0] = 0.0
    queue = [(0.0, 0)]
    while queue:
        value, node = heapq.heappop(queue)
        if value != distance[node]:
            continue
        if node == 1:
            path = []
            while node is not None:
                path.append(nodes[node])
                node = parent[node]
            return tuple(reversed(path))
        for successor, cost in graph[node]:
            candidate = value + cost
            if candidate < distance[successor]:
                distance[successor] = candidate
                parent[successor] = node
                heapq.heappush(queue, (candidate, successor))
    raise ValueError("continuous goal is unreachable")


def _continuous_inverse_action(
    state: tuple[float, float], displacement: np.ndarray,
    step_size: float, rule: ContinuousRule,
) -> np.ndarray:
    value = np.asarray(displacement, dtype=np.float64) / step_size
    if state[0] >= 0.5:
        value -= np.asarray((rule.field_drift_x, rule.field_drift_y))
        value = _rotate_vector(value, -rule.field_rotation_degrees)
    value -= np.asarray((rule.drift_x, rule.drift_y))
    value = _rotate_vector(value, -rule.rotation_degrees)
    value /= np.asarray((rule.scale_x, rule.scale_y))
    return value


def continuous_oracle_rollout(
    layout: ContinuousLayout, start: tuple[float, float],
    goal: tuple[float, float], rule: ContinuousRule, budget: int,
) -> tuple[tuple[float, float], tuple[tuple[float, float], ...]]:
    """Evaluator-only inverse-dynamics controller used to audit task solvability."""
    if budget < 1:
        raise ValueError("continuous oracle budget must be positive")
    state = start
    actions = []
    for _ in range(budget):
        if math.dist(state, goal) <= layout.goal_radius:
            break
        path = continuous_shortest_path(layout, state, goal)
        waypoint = path[1]
        vector = np.asarray(waypoint) - np.asarray(state)
        distance = float(np.linalg.norm(vector))
        direction = vector / max(distance, 1e-12)
        lower, upper = 0.0, min(distance, layout.step_size)
        action = np.zeros(2, dtype=np.float64)
        for _ in range(24):
            magnitude = (lower + upper) / 2
            candidate = _continuous_inverse_action(
                state, direction * magnitude, layout.step_size, rule,
            )
            if np.linalg.norm(candidate) <= 1 and np.max(np.abs(candidate)) <= 1:
                lower, action = magnitude, candidate
            else:
                upper = magnitude
        if lower <= 1e-6:
            break
        action *= 0.995
        following = continuous_transition(layout, state, action, rule)
        if math.dist(following, waypoint) >= math.dist(state, waypoint) - 1e-8:
            break
        actions.append(tuple(map(float, action)))
        state = following
    return state, tuple(actions)


def continuous_navigation_task(
    layout: ContinuousLayout, seed: int, rule_name: str,
    oracle_step_range: tuple[int, int],
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Sample a deterministic, solvable task using evaluator-only geometry."""
    if (len(oracle_step_range) != 2 or oracle_step_range[0] < 1
            or oracle_step_range[0] > oracle_step_range[1]):
        raise ValueError("invalid continuous oracle-step range")
    rule_stream = int.from_bytes(
        hashlib.sha256(rule_name.encode()).digest()[:4], "little",
    )
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), rule_stream, 0x434F4E54]),
    )
    for _ in range(4096):
        start = continuous_free_position(layout, rng)
        goal = continuous_free_position(layout, rng)
        distance = continuous_shortest_path_distance(layout, start, goal)
        oracle = max(1, int(math.ceil(
            max(0.0, distance - layout.goal_radius) / layout.step_size
        )))
        if oracle_step_range[0] <= oracle <= oracle_step_range[1]:
            return start, goal, oracle
    raise RuntimeError("could not sample registered continuous navigation task")


@lru_cache(maxsize=4)
def _dm_control_task(domain: str, task: str):
    """Create one process-local headless simulator; no handle reaches the learner."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from dm_control import suite  # Imported lazily so the core grid package stays light.

    environment = suite.load(domain, task, task_kwargs={"random": 0})
    expected_state_shape = (2,) if domain == "pendulum" else (4,)
    if environment.physics.get_state().shape != expected_state_shape:
        raise ValueError("registered dm_control task state layout changed")
    return environment


def dm_control_environment(
    seed: int, domain: str, task: str = "easy", *, camera_id: int = 0,
    action_repeat: int = 1, observation_history_frames: int = 2,
    camera_crop_zoom: float = 1.0,
) -> DMControlEnvironment:
    """Construct a deterministic target/layout instance from a logical seed."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x444D43]))
    if domain == "point_mass":
        target = tuple(map(float, rng.uniform(-0.18, 0.18, size=2)))
        radius = 0.015
    elif domain == "reacher":
        angle = float(rng.uniform(-math.pi, math.pi))
        radius_value = float(rng.uniform(0.07, 0.19))
        target = radius_value * math.cos(angle), radius_value * math.sin(angle)
        radius = 0.05
    elif domain == "pendulum":
        target = (0.0, 1.0)
        radius = 0.10
    else:
        raise ValueError(f"unsupported dm_control domain {domain!r}")
    environment = DMControlEnvironment(
        domain, task, int(camera_id), int(action_repeat), target, radius,
        int(observation_history_frames), float(camera_crop_zoom),
    )
    simulator = _dm_control_task(domain, task)
    if not 0 <= camera_id < simulator.physics.model.ncam:
        raise ValueError("dm_control camera id is outside the public task")
    return environment


def _prepare_dm_control(
    environment: DMControlEnvironment, rule: DMControlRule | None = None,
    step: int = 0,
):
    simulator = _dm_control_task(environment.domain, environment.task)
    physics = simulator.physics
    if environment.domain in ("point_mass", "reacher"):
        physics.named.model.geom_pos["target", "x"] = environment.target_xy[0]
        physics.named.model.geom_pos["target", "y"] = environment.target_xy[1]
        # The task target is deliberately absent from ordinary transition images.
        # A goal is supplied separately as a public goal-state image.
        physics.named.model.geom_rgba["target", "a"] = 0.0
    active = DMControlRule() if rule is None else rule
    _, gain, damping = active.active(step)
    physics.model.actuator_gainprm[:, 0] = gain
    baseline = {
        "point_mass": 1.0, "reacher": 0.01, "pendulum": 0.1,
    }[environment.domain]
    physics.model.dof_damping[:] = baseline * damping
    return simulator


def _set_dm_control_state(physics, state: tuple[float, ...]) -> None:
    value = np.asarray(state, dtype=np.float64)
    if value.shape not in ((2,), (4,)) or not np.isfinite(value).all():
        raise ValueError("dm_control raw state must be a finite supported vector")
    with physics.reset_context():
        physics.set_state(value)


def dm_control_render(
    environment: DMControlEnvironment, state: DMControlState,
) -> np.ndarray:
    """Return two public camera frames as one 64x64 RGB temporal mosaic."""
    simulator = _prepare_dm_control(environment)
    frames = []
    frame_height = int(round((IMAGE_SIZE // 2) * environment.camera_crop_zoom))
    frame_width = int(round(IMAGE_SIZE * environment.camera_crop_zoom))
    for raw in (state.previous, state.current):
        _set_dm_control_state(simulator.physics, raw)
        frame = simulator.physics.render(
            height=frame_height, width=frame_width, camera_id=environment.camera_id,
        )
        top = (frame_height - IMAGE_SIZE // 2) // 2
        left = (frame_width - IMAGE_SIZE) // 2
        frames.append(frame[
            top:top + IMAGE_SIZE // 2, left:left + IMAGE_SIZE,
        ])
    image = np.concatenate(frames, axis=0)
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or image.dtype != np.uint8:
        raise RuntimeError("dm_control renderer violated the RGB contract")
    return np.moveaxis(image, -1, 0).copy()


def dm_control_transition(
    environment: DMControlEnvironment, state: DMControlState,
    action: np.ndarray | tuple[float, ...], rule: DMControlRule,
) -> DMControlState:
    value = np.asarray(action, dtype=np.float64)
    if value.shape != (environment.action_dim,) or not np.isfinite(value).all():
        raise ValueError("dm_control action has the wrong finite vector shape")
    value = np.clip(value, -1.0, 1.0)
    rotation, _, _ = rule.active(state.step)
    if environment.action_dim == 2:
        value = _rotate_vector(value, rotation)
    elif rotation:
        raise ValueError("one-dimensional dm_control actions cannot be rotated")
    simulator = _prepare_dm_control(environment, rule, state.step)
    _set_dm_control_state(simulator.physics, state.current)
    simulator.physics.set_control(value)
    for _ in range(environment.action_repeat):
        simulator.physics.step()
    following = tuple(map(float, simulator.physics.get_state()))
    return DMControlState(state.current, following, state.step + 1)


def dm_control_end_effector(
    environment: DMControlEnvironment, raw_state: tuple[float, ...],
) -> tuple[float, float]:
    if environment.domain == "point_mass":
        return float(raw_state[0]), float(raw_state[1])
    if environment.domain == "pendulum":
        angle = float(raw_state[0])
        return math.sin(angle), math.cos(angle)
    shoulder, wrist = map(float, raw_state[:2])
    return (
        0.12 * (math.cos(shoulder) + math.cos(shoulder + wrist)),
        0.12 * (math.sin(shoulder) + math.sin(shoulder + wrist)),
    )


def dm_control_goal_raw_state(
    environment: DMControlEnvironment, goal_xy: tuple[float, float] | None = None,
) -> tuple[float, ...]:
    x, y = environment.target_xy if goal_xy is None else goal_xy
    if environment.domain == "point_mass":
        return float(x), float(y), 0.0, 0.0
    if environment.domain == "pendulum":
        return 0.0, 0.0
    first = second = 0.12
    cosine = np.clip(
        (x * x + y * y - first * first - second * second) / (2 * first * second),
        -1.0, 1.0,
    )
    wrist = math.acos(float(cosine))
    shoulder = math.atan2(y, x) - math.atan2(
        second * math.sin(wrist), first + second * math.cos(wrist),
    )
    return shoulder, wrist, 0.0, 0.0


def dm_control_random_state(
    environment: DMControlEnvironment, rule: DMControlRule,
    rng: np.random.Generator, *, burn_in_max: int = 24,
) -> DMControlState:
    if environment.domain == "point_mass":
        qpos = rng.uniform(-0.22, 0.22, size=2)
    elif environment.domain == "pendulum":
        qpos = rng.uniform(-math.pi, math.pi, size=1)
    else:
        qpos = rng.uniform(-math.pi, math.pi, size=2)
    raw = tuple(map(float, np.concatenate((qpos, np.zeros_like(qpos)))))
    state = DMControlState(raw, raw)
    for _ in range(int(rng.integers(burn_in_max + 1))):
        state = dm_control_transition(
            environment, state,
            rng.uniform(-1.0, 1.0, size=environment.action_dim), rule,
        )
    return state


def dm_control_random_goal(
    environment: DMControlEnvironment, rng: np.random.Generator,
) -> DMControlState:
    if environment.domain == "point_mass":
        xy = tuple(map(float, rng.uniform(-0.2, 0.2, size=2)))
        raw = dm_control_goal_raw_state(environment, xy)
    elif environment.domain == "reacher":
        raw = tuple(map(float, np.concatenate((
            rng.uniform(-math.pi, math.pi, size=2), np.zeros(2),
        ))))
    else:
        raw = (float(rng.uniform(-math.pi, math.pi)), 0.0)
    return DMControlState(raw, raw)


def dm_control_transition_records(
    environment: DMControlEnvironment, rule: DMControlRule,
    seed: int, rule_name: str, count: int, segments: int, purpose: str,
) -> list[tuple[DMControlState, np.ndarray, DMControlState]]:
    """Deterministically create unfiltered random trajectories for public data."""
    if segments < 1 or count < 1 or count % segments:
        raise ValueError("dm_control record count must divide into positive segments")
    if purpose not in ("context", "query"):
        raise ValueError("unknown dm_control trajectory purpose")
    stream = int.from_bytes(hashlib.sha256(rule_name.encode()).digest()[:4], "little")
    tag = 0x434F4E if purpose == "context" else 0x51555259
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), stream, tag]))
    trajectories = []
    for _ in range(segments):
        state = dm_control_random_state(environment, rule, rng)
        records = []
        for _ in range(count // segments):
            action = rng.uniform(
                -1.0, 1.0, size=environment.action_dim,
            ).astype(np.float32)
            following = dm_control_transition(environment, state, action, rule)
            records.append((state, action, following))
            state = following
        trajectories.append(records)
    return [
        trajectories[segment][step]
        for step in range(count // segments)
        for segment in range(segments)
    ]


def dm_control_goal_distance(
    environment: DMControlEnvironment, state: DMControlState,
    goal: DMControlState,
    angular_velocity_scale: float = 0.0,
) -> float:
    if angular_velocity_scale < 0:
        raise ValueError("angular-velocity distance scale must be nonnegative")
    tip_distance = math.dist(
        dm_control_end_effector(environment, state.current),
        dm_control_end_effector(environment, goal.current),
    )
    if environment.domain != "pendulum":
        return tip_distance
    velocity_distance = angular_velocity_scale * (
        float(state.current[1]) - float(goal.current[1])
    )
    return math.hypot(tip_distance, velocity_distance)


def dm_control_navigation_task(
    environment: DMControlEnvironment, seed: int, rule_name: str,
    episode_horizon: int, angular_velocity_scale: float = 0.0,
    oracle_step_range: tuple[int, int] | None = None,
) -> tuple[DMControlState, DMControlState, int]:
    """Create a deterministic task and verify it with an evaluator-only controller."""
    minimum_oracle, maximum_oracle = (
        (1, episode_horizon) if oracle_step_range is None
        else tuple(map(int, oracle_step_range))
    )
    if not 1 <= minimum_oracle <= maximum_oracle <= episode_horizon:
        raise ValueError("invalid dm_control oracle-step range")
    rule = dm_control_rule_from_name(rule_name)
    stream = int.from_bytes(hashlib.sha256(rule_name.encode()).digest()[:4], "little")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), stream, 0x4E4156]))
    goal_raw = dm_control_goal_raw_state(environment)
    goal = DMControlState(goal_raw, goal_raw)
    for _ in range(512):
        start = dm_control_random_state(environment, rule, rng, burn_in_max=0)
        if dm_control_goal_distance(
            environment, start, goal, angular_velocity_scale,
        ) < 4 * environment.target_radius:
            continue
        state = start
        for step in range(1, maximum_oracle + 1):
            rotation, gain, _ = rule.active(state.step)
            if environment.domain == "pendulum":
                angle, angular_velocity = map(float, state.current)
                wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
                if abs(wrapped) < 0.5:
                    torque = -8.0 * math.sin(angle) - 1.5 * angular_velocity
                else:
                    energy_error = (
                        0.5 * angular_velocity ** 2 + math.cos(angle) - 1.0
                    )
                    direction = np.sign(
                        angular_velocity * math.cos(angle) + 1e-6
                    )
                    torque = (
                        -3.0 * energy_error * direction
                        - 0.2 * angular_velocity
                    )
                action = np.asarray([
                    np.clip(torque / gain, -1.0, 1.0),
                ], dtype=np.float32)
                state = dm_control_transition(environment, state, action, rule)
                if dm_control_goal_distance(
                    environment, state, goal, angular_velocity_scale,
                ) <= environment.target_radius:
                    if step >= minimum_oracle:
                        return start, goal, step
                    break
                continue
            qpos = np.asarray(state.current[:2])
            qvel = np.asarray(state.current[2:])
            if environment.domain == "point_mass":
                desired = np.asarray(environment.target_xy) - qpos
                world = 18.0 * desired - 5.0 * qvel
                action = _rotate_vector(world / gain, -rotation)
            else:
                target_qpos = np.asarray(goal_raw[:2])
                error = (target_qpos - qpos + math.pi) % (2 * math.pi) - math.pi
                # Keep the evaluator-only feasibility controller stable when a
                # development screen increases the public transition interval.
                # This controller never supplies actions or features to the
                # learner or planner.
                interval_scale = (
                    1.0 if environment.action_repeat <= 12
                    else 2.0 / environment.action_repeat
                )
                joint_control = interval_scale * (
                    4.0 * error - 0.8 * qvel
                ) / gain
                action = _rotate_vector(joint_control, -rotation)
            state = dm_control_transition(
                environment, state, np.clip(action, -1.0, 1.0), rule,
            )
            if dm_control_goal_distance(
                environment, state, goal, angular_velocity_scale,
            ) <= environment.target_radius:
                if step >= minimum_oracle:
                    return start, goal, step
                break
    raise RuntimeError("could not sample a solvable dm_control navigation task")


def public_rule_from_name(name: str, environment=None):
    if isinstance(environment, DMControlEnvironment):
        return dm_control_rule_from_name(name)
    if isinstance(environment, ContinuousLayout):
        return continuous_rule_from_name(name)
    return rule_from_name(name)


@dataclass(frozen=True)
class MechanismRule:
    repeat: int = 1
    rotation_quarters: int = 0
    wind_action: int | None = None
    column_split_field: bool = False
    bounce: bool = False
    reflect_horizontal: bool = False
    row_gate: bool = False
    wind_strength: int = 1
    actuator_permutation: tuple[int, int, int, int] | None = None
    field_variant: str | None = None
    gate_variant: str | None = None
    field_strength: int = 1

    def __post_init__(self) -> None:
        if self.repeat not in (1, 2, 3):
            raise ValueError("repeat must be 1, 2, or 3")
        if self.rotation_quarters not in (0, 1, 2, 3):
            raise ValueError("rotation must be 0, 90, 180, or 270 degrees")
        if self.wind_action not in (None, 0, 1, 2, 3):
            raise ValueError("wind action must be a cardinal direction or None")
        if (isinstance(self.wind_strength, bool) or self.wind_strength not in (1, 2)
                or (self.wind_action is None and self.wind_strength != 1)):
            raise ValueError("wind strength requires a direction and strength 1 or 2")
        if self.actuator_permutation is not None and (
                not isinstance(self.actuator_permutation, tuple)
                or len(self.actuator_permutation) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in self.actuator_permutation)
                or set(self.actuator_permutation) != set(range(4))
                or self.reflect_horizontal or self.rotation_quarters):
            raise ValueError("actuator permutation must be one bijection of four cardinal actions")
        if (self.field_variant not in (None, "column_reverse", "row", "row_reverse")
                or self.column_split_field and self.field_variant is not None):
            raise ValueError("a rule may contain only one split-field parameter")
        if (type(self.field_strength) is not int or self.field_strength not in (1, 2)
                or self.field_strength != 1 and not (
                    self.column_split_field or self.field_variant is not None)):
            raise ValueError("field strength requires a split field and strength 1 or 2")
        if (self.gate_variant not in (None, "row_odd", "column_even", "column_odd")
                or self.row_gate and self.gate_variant is not None):
            raise ValueError("a rule may contain only one parity-gate parameter")


_NAMED_ACTUATOR_PERMUTATIONS = {
    "repeat_1": (0, 1, 2, 3),
    "rotate_90": (3, 2, 0, 1),
    "rotate_180": (1, 0, 3, 2),
    "rotate_270": (2, 3, 1, 0),
    "reflect_horizontal": (0, 1, 3, 2),
    "reflect_vertical": (1, 0, 2, 3),
    "reflect_diagonal": (2, 3, 0, 1),
    "reflect_antidiagonal": (3, 2, 1, 0),
}


def rule_from_name(name: str) -> MechanismRule:
    values: dict[str, int | bool | str | tuple[int, int, int, int] | None] = {
        "repeat": 1,
        "rotation_quarters": 0,
        "wind_action": None,
        "column_split_field": False,
        "bounce": False,
        "reflect_horizontal": False,
        "row_gate": False,
    }
    for token in name.split("+"):
        if token == "repeat_1":
            values["repeat"] = 1
        elif token == "repeat_2":
            values["repeat"] = 2
        elif token == "repeat_3":
            values["repeat"] = 3
        elif token == "rotate_90":
            values["rotation_quarters"] = 1
        elif token == "rotate_180":
            values["rotation_quarters"] = 2
        elif token == "rotate_270":
            values["rotation_quarters"] = 3
        elif token in {
            "wind_north", "wind_south", "wind_west", "wind_east",
            "wind_north_2", "wind_south_2", "wind_west_2", "wind_east_2",
        }:
            if values["wind_action"] is not None:
                raise ValueError("a rule may contain only one constant-wind direction")
            direction = token[:-2] if token.endswith("_2") else token
            values["wind_action"] = {
                "wind_north": 0, "wind_south": 1,
                "wind_west": 2, "wind_east": 3,
            }[direction]
            values["wind_strength"] = 2 if token.endswith("_2") else 1
        elif token in {"reflect_vertical", "reflect_diagonal", "reflect_antidiagonal"}:
            if values.get("actuator_permutation") is not None:
                raise ValueError("a rule may contain only one actuator permutation")
            values["actuator_permutation"] = _NAMED_ACTUATOR_PERMUTATIONS[token]
        elif token.startswith("perm_"):
            digits = token.removeprefix("perm_")
            if len(digits) != 4 or set(digits) != set("0123"):
                raise ValueError("actuator permutation requires each of 0,1,2,3 exactly once")
            permutation = tuple(map(int, digits))
            if permutation in _NAMED_ACTUATOR_PERMUTATIONS.values():
                raise ValueError("use the canonical named actuator instead of a permutation alias")
            if values.get("actuator_permutation") is not None:
                raise ValueError("a rule may contain only one actuator permutation")
            values["actuator_permutation"] = permutation
        elif token in {
            "field_column_split_2", "field_column_split_reverse_2",
            "field_row_split_2", "field_row_split_reverse_2",
        }:
            if values.get("column_split_field") or values.get("field_variant") is not None:
                raise ValueError("a rule may contain only one split-field parameter")
            field = rule_from_name(token[:-2])
            values["column_split_field"] = field.column_split_field
            values["field_variant"] = field.field_variant
            values["field_strength"] = 2
        elif token in {"field_column_split_reverse", "field_row_split", "field_row_split_reverse"}:
            if values.get("field_variant") is not None:
                raise ValueError("a rule may contain only one split-field parameter")
            values["field_variant"] = {
                "field_column_split_reverse": "column_reverse",
                "field_row_split": "row", "field_row_split_reverse": "row_reverse",
            }[token]
        elif token in {"row_gate_odd", "column_gate", "column_gate_odd"}:
            if values.get("gate_variant") is not None:
                raise ValueError("a rule may contain only one parity-gate parameter")
            values["gate_variant"] = {
                "row_gate_odd": "row_odd", "column_gate": "column_even",
                "column_gate_odd": "column_odd",
            }[token]
        elif token in {
            "field_column_split", "bounce", "reflect_horizontal", "row_gate",
        }:
            if token == "field_column_split" and values.get("field_strength") == 2:
                raise ValueError("a rule may contain only one split-field parameter")
            values[{
                "field_column_split": "column_split_field",
            }.get(token, token)] = True
        else:
            raise ValueError(f"unknown mechanism token {token!r}")
    return MechanismRule(**values)


def _neighbors(grid: np.ndarray, position: tuple[int, int]) -> Iterable[tuple[int, int]]:
    for dr, dc in DELTAS[:4]:
        candidate = (position[0] + dr, position[1] + dc)
        if grid[candidate] == 0:
            yield candidate


def _connected(grid: np.ndarray) -> bool:
    free = np.argwhere(grid == 0)
    start = tuple(map(int, free[0]))
    seen = {start}
    queue = deque([start])
    while queue:
        for successor in _neighbors(grid, queue.popleft()):
            if successor not in seen:
                seen.add(successor)
                queue.append(successor)
    return len(seen) == len(free)


def mechanism_grid(
    seed: int, interior_obstacle_range: tuple[int, int] = (24, 48),
    *, topology: str = "random_cells", wall_count: int = 2,
    wall_gap_width: int = 3,
    logical_grid_size: tuple[int, int] = (HEIGHT, WIDTH),
) -> np.ndarray:
    """Create a varied connected map with a one-cell boundary wall."""
    if (len(logical_grid_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in logical_grid_size)
            or any(value < 9 or value > IMAGE_SIZE for value in logical_grid_size)):
        raise ValueError("logical grid dimensions must be integers in [9,64]")
    height, width = logical_grid_size
    if (len(interior_obstacle_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in interior_obstacle_range)
            or not 0 <= interior_obstacle_range[0] <= interior_obstacle_range[1]
            or interior_obstacle_range[1] > (height - 4) * (width - 4)):
        raise ValueError("invalid MechanismGrid interior obstacle range")
    if topology not in ("random_cells", "random_walls"):
        raise ValueError("unsupported MechanismGrid topology")
    if (isinstance(wall_count, bool) or not isinstance(wall_count, int)
            or wall_count < 1):
        raise ValueError("MechanismGrid wall count must be positive")
    if (isinstance(wall_gap_width, bool)
            or not isinstance(wall_gap_width, int)
            or not 1 <= wall_gap_width <= min(height, width) - 5):
        raise ValueError("invalid MechanismGrid wall gap width")
    rng = np.random.default_rng(seed)
    if topology == "random_walls":
        grid = np.ones((height, width), dtype=np.uint8)
        grid[1:-1, 1:-1] = 0
        for index in range(wall_count):
            previous = grid.copy()
            vertical = bool((seed + index) % 2)
            if vertical:
                position = int(rng.integers(4, width - 4))
                gap = int(rng.integers(2, height - 2 - wall_gap_width + 1))
                grid[2:-2, position] = 1
                grid[gap:gap + wall_gap_width, position] = 0
            else:
                position = int(rng.integers(4, height - 4))
                gap = int(rng.integers(2, width - 2 - wall_gap_width + 1))
                grid[position, 2:-2] = 1
                grid[position, gap:gap + wall_gap_width] = 0
            if not _connected(grid):
                grid = previous
        return grid
    for _ in range(100):
        grid = np.ones((height, width), dtype=np.uint8)
        grid[1:-1, 1:-1] = 0
        candidates = [
            (row, column)
            for row in range(2, height - 2)
            for column in range(2, width - 2)
        ]
        rng.shuffle(candidates)
        target = int(rng.integers(
            interior_obstacle_range[0], interior_obstacle_range[1] + 1,
        ))
        placed = 0
        for cell in candidates:
            if placed == target:
                break
            grid[cell] = 1
            if _connected(grid):
                placed += 1
            else:
                grid[cell] = 0
        # Reject maps on which repeat-3 has only tiny reachable components.
        free = [tuple(map(int, cell)) for cell in np.argwhere(grid == 0)]
        probes = rng.choice(len(free), size=min(12, len(free)), replace=False)
        if max(
            max(reachable_distances(grid, MechanismRule(repeat=3), free[int(i)]).values())
            for i in probes
        ) >= 8:
            return grid
    raise RuntimeError("could not construct a diverse repeat-3-compatible map")


def grid_raster_layout(grid_shape: tuple[int, int]) -> tuple[int, int, int]:
    """Return a square cell size and centered row/column margins."""
    if (len(grid_shape) != 2 or any(value < 1 for value in grid_shape)
            or max(grid_shape) > IMAGE_SIZE):
        raise ValueError("grid does not fit the public RGB canvas")
    cell_size = min(IMAGE_SIZE // grid_shape[0], IMAGE_SIZE // grid_shape[1])
    row_margin = (IMAGE_SIZE - grid_shape[0] * cell_size) // 2
    column_margin = (IMAGE_SIZE - grid_shape[1] * cell_size) // 2
    return cell_size, row_margin, column_margin


@lru_cache(maxsize=4096)
def _cached_base_rgb(grid_shape: tuple[int, int], occupied: bytes) -> np.ndarray:
    """Cache only the immutable wall raster; actor pixels are painted on copies."""
    grid = np.frombuffer(occupied, dtype=np.bool_).reshape(grid_shape)
    cell_size, row_margin, column_margin = grid_raster_layout(grid.shape)
    image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 246, dtype=np.uint8)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            top = row_margin + row * cell_size
            left = column_margin + column * cell_size
            image[top:top + cell_size, left:left + cell_size] = (
                WALL_RGB if grid[row, column] else FLOOR_RGB
            )
            if cell_size >= 3:
                image[top, left:left + cell_size] = GRID_RGB
                image[top:top + cell_size, left] = GRID_RGB
    image.flags.writeable = False
    return image


def _base_rgb(grid: np.ndarray) -> np.ndarray:
    # Use content rather than object identity so mutable test layouts cannot
    # return stale walls. Every caller receives an independent writable image.
    return _cached_base_rgb(tuple(grid.shape), (grid != 0).tobytes()).copy()


def _paint_cell(
    image: np.ndarray, cell: tuple[int, int], color: np.ndarray,
    grid_shape: tuple[int, int] = (HEIGHT, WIDTH),
) -> None:
    cell_size, row_margin, column_margin = grid_raster_layout(grid_shape)
    inset = int(cell_size >= 3)
    top = row_margin + cell[0] * cell_size + inset
    left = column_margin + cell[1] * cell_size + inset
    image[
        top:top + cell_size - inset,
        left:left + cell_size - inset,
    ] = color


def render_observation(grid: np.ndarray, position: tuple[int, int]) -> np.ndarray:
    """Return one complete public observation as an RGB PNG-compatible raster."""
    if grid[position] != 0:
        raise ValueError("agent must occupy a traversable cell")
    image = _base_rgb(grid)
    _paint_cell(image, position, AGENT_RGB, grid.shape)
    return np.moveaxis(image, -1, 0)


def _rotate_action(action: int, quarters: int) -> int:
    if action == 4:
        return action
    clockwise = (0, 3, 1, 2)
    return clockwise[(clockwise.index(action) + quarters) % 4]


def _advance(
    grid: np.ndarray, position: tuple[int, int], delta: tuple[int, int]
) -> tuple[tuple[int, int], bool]:
    candidate = (position[0] + delta[0], position[1] + delta[1])
    if bool(grid[candidate]):
        return position, True
    return candidate, False


def _actuator_action(action: int, rule: MechanismRule) -> int:
    """One shared actuator permutation for MG and retained KeyDoor rules."""
    mapped = {2: 3, 3: 2}.get(action, action) if rule.reflect_horizontal else action
    if rule.actuator_permutation is not None and action != 4:
        mapped = rule.actuator_permutation[action]
    return _rotate_action(mapped, rule.rotation_quarters)


def transition(
    grid: np.ndarray,
    position: tuple[int, int],
    action: int,
    rule: MechanismRule,
) -> tuple[int, int]:
    """Execute one public action under the environment's hidden rule."""
    if action not in range(NUM_ACTIONS):
        raise ValueError("action must be in [0,4]")
    current = position
    if action != 4:
        executed = _actuator_action(action, rule)
        horizontal = executed in (2, 3)
        gated = (
            rule.row_gate and horizontal and current[0] % 2 == 0
            or rule.gate_variant == "row_odd" and horizontal and current[0] % 2 == 1
            or rule.gate_variant == "column_even" and not horizontal and current[1] % 2 == 0
            or rule.gate_variant == "column_odd" and not horizontal and current[1] % 2 == 1
        )
        if not gated:
            delta = DELTAS[executed]
            for _ in range(rule.repeat):
                following, collision = _advance(grid, current, delta)
                if collision:
                    if rule.bounce:
                        current, _ = _advance(grid, current, (-delta[0], -delta[1]))
                    break
                current = following
    if rule.wind_action is not None:
        for _ in range(rule.wind_strength):
            current, _ = _advance(grid, current, DELTAS[rule.wind_action])
    if rule.column_split_field:
        field_delta = DELTAS[1] if current[1] <= grid.shape[1] // 2 else DELTAS[0]
        for _ in range(rule.field_strength):
            current, _ = _advance(grid, current, field_delta)
    elif rule.field_variant is not None:
        if rule.field_variant == "column_reverse":
            field_action = 0 if current[1] <= grid.shape[1] // 2 else 1
        else:
            field_action = 3 if current[0] <= grid.shape[0] // 2 else 2
            if rule.field_variant == "row_reverse":
                field_action = 2 if field_action == 3 else 3
        for _ in range(rule.field_strength):
            current, _ = _advance(grid, current, DELTAS[field_action])
    return current


def distance_field(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Unit-step geodesic labels used only to train the source distance head."""
    distance = np.full(grid.shape, -1, dtype=np.float32)
    distance[start] = 0
    queue = deque([start])
    while queue:
        row, column = queue.popleft()
        for successor in _neighbors(grid, (row, column)):
            if distance[successor] < 0:
                distance[successor] = distance[row, column] + 1
                queue.append(successor)
    return distance


def reachable_distances(
    grid: np.ndarray, rule: MechanismRule, start: tuple[int, int]
) -> dict[tuple[int, int], int]:
    """Evaluator-only reachability check; never available to the planner."""
    distance = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for action in range(NUM_ACTIONS):
            successor = transition(grid, state, action, rule)
            if successor not in distance:
                distance[successor] = distance[state] + 1
                queue.append(successor)
    return distance


def goal_reachable_distances(
    grid: np.ndarray, rule: MechanismRule, goal: tuple[int, int],
) -> dict[tuple[int, int], int]:
    """Evaluator/source-label minimum real-action counts to one goal.

    This reverse breadth-first search is equivalent to calling
    ``reachable_distances`` from every public state and selecting ``goal``;
    it must never be made available to a planner.
    """
    states = [tuple(map(int, cell)) for cell in np.argwhere(grid == 0)]
    if goal not in states:
        raise ValueError("goal must be a free public state")
    predecessors = {state: [] for state in states}
    for state in states:
        for action in range(NUM_ACTIONS):
            predecessors[transition(grid, state, action, rule)].append(state)
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        state = queue.popleft()
        for predecessor in predecessors[state]:
            if predecessor not in distance:
                distance[predecessor] = distance[state] + 1
                queue.append(predecessor)
    return distance


def fixed_navigation_task(
    seed: int, rule_name: str, minimum_oracle_steps: int = 8,
    grid: np.ndarray | None = None, maximum_oracle_steps: int | None = None,
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """Choose a deterministic reachable start/goal for evaluation only."""
    if (isinstance(minimum_oracle_steps, bool)
            or not isinstance(minimum_oracle_steps, int)
            or minimum_oracle_steps < 1):
        raise ValueError("minimum_oracle_steps must be a positive integer")
    if (maximum_oracle_steps is not None
            and (isinstance(maximum_oracle_steps, bool)
                 or not isinstance(maximum_oracle_steps, int)
                 or maximum_oracle_steps < minimum_oracle_steps)):
        raise ValueError("maximum_oracle_steps must be at least the minimum")
    grid = mechanism_grid(seed) if grid is None else grid
    rule = rule_from_name(rule_name)
    free = [tuple(map(int, value)) for value in np.argwhere(grid == 0)]
    rng = np.random.default_rng(seed * 1000 + sum(map(ord, rule_name)))
    for start_index in rng.permutation(len(free)):
        start = free[int(start_index)]
        distances = reachable_distances(grid, rule, start)
        candidates = [
            state for state, value in distances.items()
            if (value >= minimum_oracle_steps
                and (maximum_oracle_steps is None
                     or value <= maximum_oracle_steps))
        ]
        if candidates:
            goal = candidates[int(rng.integers(len(candidates)))]
            return start, goal, distances[goal]
    raise RuntimeError("could not construct a reachable navigation task")


@dataclass(frozen=True)
class KeyDoorState:
    position: tuple[int, int]
    keys: int = 0


@dataclass(frozen=True)
class KeyDoorLayout:
    grid: np.ndarray
    keys: tuple[tuple[int, int], ...]
    doors: tuple[tuple[int, int], ...]
    start: tuple[int, int]
    goal: tuple[int, int]
    goal_columns: tuple[int, int]

    @property
    def num_keys(self) -> int:
        return len(self.keys)

    @property
    def all_keys(self) -> int:
        return (1 << self.num_keys) - 1


def _uniform_feasible_keydoor_task(grid, doors, available, room_columns, rng, step_range):
    """Uniformly sample all feasible ordered key/start/goal tuples on one map.

    Separating walls force keys to be collected in room order. Consequently
    the exact normal-action distance is the sum of geometric distances with
    zero, one, then all doors open. This is task construction outside learners
    and planners; it changes no transition or observation interface.
    """
    first = np.asarray(available[0], dtype=np.int64)
    goals = np.asarray([p for p in available[-1]
                        if sum(abs(a-b) for a,b in zip(p,doors[-1])) >= 3], dtype=np.int64)
    if not len(goals): return None
    low, high = step_range
    def distances(sources, targets, opened):
        layout = grid.copy()
        for door in doors[opened:]: layout[door] = 1
        result = np.asarray([distance_field(layout,tuple(source))[targets[:,0],targets[:,1]]
                             for source in sources], dtype=np.int32)
        return np.where(result < 0, high+1, result)
    # Both starts and first keys lie in the first room.
    initial = distances(first,first,0)
    separated = np.abs(first[:,None,:]-first[None,:,:]).sum(-1) >= 3
    if len(doors) == 1:
        final = distances(first,goals,1)
        total = initial[:,:,None] + final[None,:,:]
        feasible = (total>=low) & (total<=high) & separated[:,:,None]
        choices = np.flatnonzero(feasible)
        if not len(choices): return None
        start_index,key_index,goal_index = np.unravel_index(int(choices[int(rng.integers(len(choices)))]),feasible.shape)
        keys = (tuple(map(int,first[key_index])),)
    else:
        middle = np.asarray(available[1],dtype=np.int64)
        between = distances(first,middle,1)
        final = distances(middle,goals,2)
        total = initial[:,:,None,None] + between[None,:,:,None] + final[None,None,:,:]
        feasible = (total>=low) & (total<=high) & separated[:,:,None,None]
        choices = np.flatnonzero(feasible)
        if not len(choices): return None
        start_index,key_index,second_index,goal_index = np.unravel_index(int(choices[int(rng.integers(len(choices)))]),feasible.shape)
        keys = (tuple(map(int,first[key_index])),tuple(map(int,middle[second_index])))
    layout = KeyDoorLayout(grid,keys,doors,tuple(map(int,first[start_index])),
                           tuple(map(int,goals[goal_index])),room_columns[-1])
    actual = keydoor_reachable_distances(layout,KeyDoorState(layout.start),MechanismRule())
    target = KeyDoorState(layout.goal,layout.all_keys)
    assert target in actual and low <= actual[target] <= high
    return layout


def keydoor_grid(
    seed: int, num_keys: int, *, interior_obstacles: int = 12,
    oracle_step_range: tuple[int, int] | None = None,
    task_placement: str = "uniform",
) -> KeyDoorLayout:
    """Build chambers separated by full walls with exactly one locked opening each."""
    if num_keys not in (1, 2):
        raise ValueError("Keydoor supports one or two keys")
    if not 0 <= interior_obstacles <= 36:
        raise ValueError("interior_obstacles must be in [0,36]")
    if task_placement not in ("uniform", "uniform_feasible_short_task"):
        raise ValueError("unsupported KeyDoor task placement")
    if oracle_step_range is None:
        oracle_step_range = (10, 26) if num_keys == 1 else (15, 38)
    if (len(oracle_step_range) != 2 or oracle_step_range[0] < 1
            or oracle_step_range[0] > oracle_step_range[1]):
        raise ValueError("invalid Keydoor oracle-step range")
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        if num_keys == 1:
            barrier_columns = (int(rng.integers(6, 9)),)
        else:
            barrier_columns = (
                int(rng.integers(4, 6)), int(rng.integers(9, 11)),
            )
        boundaries = (0, *barrier_columns, WIDTH - 1)
        room_columns = tuple(
            (boundaries[index] + 1, boundaries[index + 1] - 1)
            for index in range(len(boundaries) - 1)
        )
        grid = np.ones((HEIGHT, WIDTH), dtype=np.uint8)
        grid[1:-1, 1:-1] = 0
        doors = tuple((int(rng.integers(2, HEIGHT - 2)), column)
                      for column in barrier_columns)
        for column in barrier_columns:
            grid[1:-1, column] = 1
        for door in doors:
            grid[door] = 0
        protected = {door for door in doors}
        for row, column in doors:
            protected.update(((row, column - 1), (row, column + 1)))
        room_cells = [
            [(row, column) for row in range(1, HEIGHT - 1)
             for column in range(first, last + 1)]
            for first, last in room_columns
        ]
        candidates = [cell for room in room_cells for cell in room
                      if cell not in protected]
        rng.shuffle(candidates)
        for cell in candidates[:interior_obstacles]:
            grid[cell] = 1
            if not _connected(grid):
                grid[cell] = 0
        if not _connected(grid):
            continue
        available = [[cell for cell in room if grid[cell] == 0]
                     for room in room_cells]
        if any(len(room) < 3 for room in available):
            continue
        if task_placement == "uniform_feasible_short_task":
            selected = _uniform_feasible_keydoor_task(grid,doors,available,room_columns,rng,oracle_step_range)
            if selected is not None: return selected
            continue
        start = available[0][int(rng.integers(len(available[0])))]
        choices = [cell for cell in available[0]
                   if cell != start and sum(abs(a - b) for a, b in zip(cell, start)) >= 3]
        if not choices:
            continue
        first_key = choices[int(rng.integers(len(choices)))]
        keys = (first_key,)
        if num_keys == 2:
            second_room = available[1]
            keys += (second_room[int(rng.integers(len(second_room)))],)
        last_door = doors[-1]
        last_room = [cell for cell in available[-1]
                     if sum(abs(a - b) for a, b in zip(cell, last_door)) >= 3]
        if not last_room:
            continue
        goal = last_room[int(rng.integers(len(last_room)))]
        layout = KeyDoorLayout(
            grid, keys, doors, start, goal, room_columns[-1],
        )
        normal = MechanismRule()
        target = KeyDoorState(goal, layout.all_keys)
        reachable = keydoor_reachable_distances(
            layout, KeyDoorState(start), normal,
        )
        if (target in reachable
                and oracle_step_range[0] <= reachable[target] <= oracle_step_range[1]):
            return layout
    raise RuntimeError("could not generate connected Keydoor chambers")


def render_keydoor_observation(
    layout: KeyDoorLayout, state: KeyDoorState,
) -> np.ndarray:
    """Render the complete public Markov state into the same RGB image format."""
    image = _base_rgb(layout.grid)
    for index, (key, door) in enumerate(zip(layout.keys, layout.doors, strict=True)):
        held = bool(state.keys & (1 << index))
        if not held:
            _paint_cell(image, key, KEY_RGB[index])
        _paint_cell(image, door, OPEN_DOOR_RGB if held else CLOSED_DOOR_RGB[index])
        if held:
            # A small public inventory badge in the otherwise unused margin.
            image[0:2, 2 + index * 4:5 + index * 4] = KEY_RGB[index]
    _paint_cell(image, state.position, AGENT_RGB)
    return np.moveaxis(image, -1, 0)


def decode_keydoor_state(observation: np.ndarray) -> KeyDoorState:
    if observation.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("expected public RGB observation [3,64,64]")
    image = np.moveaxis(observation, 0, -1)
    hits = np.argwhere(np.all(image == AGENT_RGB, axis=-1))
    if not len(hits):
        raise ValueError("public observation has no visible agent")
    pixel = hits[0]
    position = (
        int((pixel[0] - IMAGE_MARGIN) // CELL_SIZE),
        int((pixel[1] - IMAGE_MARGIN) // CELL_SIZE),
    )
    keys = sum((1 << index) for index in range(2)
               if np.all(image[0, 2 + index * 4] == KEY_RGB[index]))
    return KeyDoorState(position, keys)


def keydoor_transition(
    layout: KeyDoorLayout, state: KeyDoorState, action: int,
    rule: MechanismRule,
) -> KeyDoorState:
    if action not in range(NUM_ACTIONS):
        raise ValueError("action must be in [0,4]")
    if (rule.repeat != 1 or rule.wind_action is not None or rule.column_split_field
            or rule.row_gate or rule.actuator_permutation is not None
            or rule.field_variant is not None or rule.gate_variant is not None):
        raise ValueError("unregistered Keydoor motion mechanism")

    def advance(position: tuple[int, int], delta: tuple[int, int]):
        candidate = (position[0] + delta[0], position[1] + delta[1])
        if bool(layout.grid[candidate]):
            return position, True
        for index, door in enumerate(layout.doors):
            if candidate == door and not state.keys & (1 << index):
                return position, True
        return candidate, False

    position = state.position
    if action != 4:
        executed = _actuator_action(action, rule)
        delta = DELTAS[executed]
        position, collision = advance(position, delta)
        if collision and rule.bounce:
            position, _ = advance(position, (-delta[0], -delta[1]))
    keys = state.keys
    for index, key in enumerate(layout.keys):
        if position == key:
            keys |= 1 << index
    return KeyDoorState(position, keys)


def keydoor_reachable_distances(
    layout: KeyDoorLayout, start: KeyDoorState, rule: MechanismRule,
) -> dict[KeyDoorState, int]:
    distance = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for action in range(NUM_ACTIONS):
            successor = keydoor_transition(layout, state, action, rule)
            if successor not in distance:
                distance[successor] = distance[state] + 1
                queue.append(successor)
    return distance


def keydoor_goal_distances(
    layout: KeyDoorLayout, goal: KeyDoorState,
    rule: MechanismRule | None = None,
) -> dict[KeyDoorState, int]:
    """Source-label-only shortest paths in the public augmented state graph."""
    reverse: dict[KeyDoorState, list[KeyDoorState]] = {}
    rule = MechanismRule() if rule is None else rule
    free = [tuple(map(int, cell)) for cell in np.argwhere(layout.grid == 0)]
    for keys in range(layout.all_keys + 1):
        for position in free:
            state = KeyDoorState(position, keys)
            for action in range(NUM_ACTIONS):
                successor = keydoor_transition(layout, state, action, rule)
                reverse.setdefault(successor, []).append(state)
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        state = queue.popleft()
        for predecessor in reverse.get(state, []):
            if predecessor not in distance:
                distance[predecessor] = distance[state] + 1
                queue.append(predecessor)
    return distance


def public_environment(
    seed: int, benchmark: str, num_keys: int = 0, *,
    mechanism_grid_interior_obstacle_range: tuple[int, int] | None = None,
    mechanism_grid_topology: str = "random_cells",
    mechanism_grid_wall_count: int = 2,
    mechanism_grid_wall_gap_width: int = 3,
    logical_grid_size: tuple[int, int] = (HEIGHT, WIDTH),
    keydoor_interior_obstacles: int | None = None,
    keydoor_oracle_step_range: tuple[int, int] | None = None,
    keydoor_task_placement: str = "uniform",
    continuous_obstacle_count: int = 5,
    continuous_agent_radius: float = 0.025,
    continuous_step_size: float = 0.065,
    continuous_goal_radius: float = 0.055,
    dm_control_domain: str | None = None,
    dm_control_task: str = "easy",
    dm_control_camera_id: int = 0,
    dm_control_action_repeat: int = 1,
    dm_control_camera_crop_zoom: float = 1.0,
    observation_history_frames: int = 2,
):
    if benchmark == "mechanism_grid":
        if mechanism_grid_interior_obstacle_range is None:
            raise ValueError("registered MechanismGrid topology parameters are required")
        return mechanism_grid(
            seed, mechanism_grid_interior_obstacle_range,
            topology=mechanism_grid_topology,
            wall_count=mechanism_grid_wall_count,
            wall_gap_width=mechanism_grid_wall_gap_width,
            logical_grid_size=logical_grid_size,
        )
    if benchmark == "keydoor":
        if keydoor_interior_obstacles is None or keydoor_oracle_step_range is None:
            raise ValueError("registered Keydoor topology parameters are required")
        return keydoor_grid(
            seed, num_keys,
            interior_obstacles=keydoor_interior_obstacles,
            oracle_step_range=keydoor_oracle_step_range,
            task_placement=keydoor_task_placement,
        )
    if benchmark == "continuous_2d":
        return continuous_layout(
            seed, continuous_obstacle_count,
            agent_radius=continuous_agent_radius,
            step_size=continuous_step_size,
            goal_radius=continuous_goal_radius,
        )
    if benchmark == "dm_control":
        if dm_control_domain is None:
            raise ValueError("registered dm_control domain is required")
        return dm_control_environment(
            seed, dm_control_domain, dm_control_task,
            camera_id=dm_control_camera_id,
            action_repeat=dm_control_action_repeat,
            observation_history_frames=observation_history_frames,
            camera_crop_zoom=dm_control_camera_crop_zoom,
        )
    raise ValueError(f"unknown benchmark {benchmark!r}")


def public_layout_sha256(environment) -> str:
    """Evaluator-only fingerprint of static public geometry, excluding task states."""
    if isinstance(environment, KeyDoorLayout):
        payload = (environment.grid.tobytes() + repr((environment.keys, environment.doors)).encode())
    elif isinstance(environment, np.ndarray):
        payload = environment.tobytes()
    else:
        raise ValueError("static discrete layout fingerprint requires MechanismGrid or KeyDoor")
    return hashlib.sha256(payload).hexdigest()


def public_environment_from_spec(seed: int, spec: dict):
    """Construct a registered environment from its resolved config entry."""
    benchmark = spec.get("benchmark", "mechanism_grid")
    if benchmark == "mechanism_grid":
        return public_environment(
            seed, benchmark,
            mechanism_grid_interior_obstacle_range=tuple(
                spec.get("mechanism_grid_interior_obstacle_range", (24, 48))
            ),
            mechanism_grid_topology=spec.get(
                "mechanism_grid_topology", "random_cells",
            ),
            mechanism_grid_wall_count=int(spec.get(
                "mechanism_grid_wall_count", 2,
            )),
            mechanism_grid_wall_gap_width=int(spec.get(
                "mechanism_grid_wall_gap_width", 3,
            )),
            logical_grid_size=tuple(spec.get(
                "logical_grid_size", (HEIGHT, WIDTH),
            )),
        )
    if benchmark == "continuous_2d":
        return public_environment(
            seed, benchmark,
            continuous_obstacle_count=int(spec["continuous_obstacle_count"]),
            continuous_agent_radius=float(spec["continuous_agent_radius"]),
            continuous_step_size=float(spec["continuous_step_size"]),
            continuous_goal_radius=float(spec["continuous_goal_radius"]),
        )
    if benchmark == "dm_control":
        return public_environment(
            seed, benchmark,
            dm_control_domain=spec["dm_control_domain"],
            dm_control_task=spec.get("dm_control_task", "easy"),
            dm_control_camera_id=int(spec["dm_control_camera_id"]),
            dm_control_action_repeat=int(spec["dm_control_action_repeat"]),
            dm_control_camera_crop_zoom=float(spec.get(
                "dm_control_camera_crop_zoom", 1.0,
            )),
            observation_history_frames=int(spec["observation_history_frames"]),
        )
    return public_environment(
        seed, benchmark, int(spec["num_keys"]),
        keydoor_interior_obstacles=int(spec["keydoor_interior_obstacles"]),
        keydoor_oracle_step_range=tuple(spec["keydoor_oracle_step_range"]),
        keydoor_task_placement=spec.get("keydoor_task_placement", "uniform"),
    )


def public_render(environment, state) -> np.ndarray:
    if isinstance(environment, DMControlEnvironment):
        return dm_control_render(environment, state)
    if isinstance(environment, ContinuousLayout):
        return render_continuous_observation(environment, state)
    if isinstance(environment, KeyDoorLayout):
        return render_keydoor_observation(environment, state)
    return render_observation(environment, state)


def public_transition(environment, state, action, rule):
    if isinstance(environment, DMControlEnvironment):
        if not isinstance(rule, DMControlRule):
            raise ValueError("dm_control environment requires DMControlRule")
        return dm_control_transition(environment, state, action, rule)
    if isinstance(environment, ContinuousLayout):
        if not isinstance(rule, ContinuousRule):
            raise ValueError("continuous environment requires ContinuousRule")
        return continuous_transition(environment, state, action, rule)
    if isinstance(environment, KeyDoorLayout):
        return keydoor_transition(environment, state, action, rule)
    return transition(environment, state, action, rule)


def public_navigation_task(
    environment, seed: int, rule_name: str, spec: dict | None = None,
):
    if isinstance(environment, DMControlEnvironment):
        horizon = 100 if spec is None else int(spec["episode_horizon"])
        velocity_scale = (
            0.0 if spec is None else
            float(spec.get("dm_control_angular_velocity_scale", 0.0))
        )
        return dm_control_navigation_task(
            environment, seed, rule_name, horizon, velocity_scale,
            None if spec is None or not spec.get(
                "enforce_oracle_step_range", False,
            ) else
            tuple(spec["oracle_step_range"]),
        )
    if isinstance(environment, ContinuousLayout):
        oracle_range = (6, 12) if spec is None else tuple(
            spec.get("oracle_step_range", (6, 12))
        )
        return continuous_navigation_task(
            environment, seed, rule_name, oracle_range,
        )
    if isinstance(environment, KeyDoorLayout):
        start = KeyDoorState(environment.start)
        goal = KeyDoorState(environment.goal, environment.all_keys)
        distance = keydoor_reachable_distances(
            environment, start, rule_from_name(rule_name),
        )
        if goal not in distance:
            raise ValueError("registered Keydoor goal is unreachable")
        return start, goal, distance[goal]
    oracle_range = None if spec is None else spec.get(
        "oracle_step_range", spec.get("navigation_oracle_step_range"),
    )
    minimum = int(oracle_range[0]) if oracle_range is not None else (
        8 if spec is None else int(spec.get(
            "minimum_oracle_steps",
            spec.get("navigation_minimum_oracle_steps", 8),
        ))
    )
    maximum = int(oracle_range[1]) if oracle_range is not None else None
    return fixed_navigation_task(
        seed, rule_name, minimum, environment, maximum,
    )


def public_states(environment, rule):
    if isinstance(environment, (ContinuousLayout, DMControlEnvironment)):
        raise ValueError("continuous public state space cannot be enumerated")
    if isinstance(environment, KeyDoorLayout):
        return list(keydoor_reachable_distances(
            environment, KeyDoorState(environment.start), rule,
        ))
    return [tuple(map(int, cell)) for cell in np.argwhere(environment == 0)]


def public_state_id(state, environment=None) -> int:
    if isinstance(state, KeyDoorState):
        return state.keys * HEIGHT * WIDTH + state.position[0] * WIDTH + state.position[1]
    if isinstance(environment, ContinuousLayout):
        x = min(IMAGE_SIZE - 1, max(0, int(round(float(state[0]) * (IMAGE_SIZE - 1)))))
        y = min(IMAGE_SIZE - 1, max(0, int(round(float(state[1]) * (IMAGE_SIZE - 1)))))
        return y * IMAGE_SIZE + x
    if isinstance(environment, DMControlEnvironment):
        if not isinstance(state, DMControlState):
            raise ValueError("dm_control state id requires evaluator state")
        value = np.round(np.asarray((*state.previous, *state.current)), 7)
        return int.from_bytes(hashlib.sha256(value.tobytes()).digest()[:8], "little")
    width = WIDTH if environment is None else int(environment.shape[1])
    return state[0] * width + state[1]


def public_observation_state(observation: np.ndarray, environment=None):
    if observation.shape != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("expected public RGB observation [3,64,64]")
    image = np.moveaxis(observation, 0, -1)
    if isinstance(environment, KeyDoorLayout):
        return decode_keydoor_state(observation)
    if isinstance(environment, ContinuousLayout):
        return decode_continuous_state(observation, environment)
    if isinstance(environment, DMControlEnvironment):
        raise ValueError("dm_control simulator state is not decoded from learner RGB")
    if environment is None:
        raise ValueError("MechanismGrid observation decoding requires its public map")
    hits = np.argwhere(np.all(image == AGENT_RGB, axis=-1))
    if not len(hits):
        raise ValueError("public observation has no visible agent")
    pixel = hits[0]
    cell_size, row_margin, column_margin = grid_raster_layout(environment.shape)
    return (int((pixel[0] - row_margin) // cell_size),
            int((pixel[1] - column_margin) // cell_size))


def public_goal_distances(
    environment, goal, rule: MechanismRule | None = None,
) -> dict:
    if isinstance(environment, (ContinuousLayout, DMControlEnvironment)):
        raise ValueError(
            "continuous goal distance is queried pointwise, not enumerated"
        )
    if isinstance(environment, KeyDoorLayout):
        return keydoor_goal_distances(environment, goal, rule)
    field = distance_field(environment, goal)
    return {tuple(map(int, cell)): float(field[tuple(cell)])
            for cell in np.argwhere(field >= 0)}


def public_success(
    environment, state, goal, dm_control_angular_velocity_scale: float = 0.0,
) -> bool:
    if isinstance(environment, DMControlEnvironment):
        return dm_control_goal_distance(
            environment, state, goal, dm_control_angular_velocity_scale,
        ) <= environment.target_radius
    if isinstance(environment, ContinuousLayout):
        return math.dist(state, goal) <= environment.goal_radius
    return state == goal
