"""Render appendix sequences from the registered simulators into a fresh run directory."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
from PIL import Image, ImageDraw

from world_model_icl.environment import (
    AGENT_RGB,
    ContinuousLayout,
    DMControlEnvironment,
    DMControlState,
    KeyDoorState,
    _prepare_dm_control,
    _set_dm_control_state,
    public_environment_from_spec,
    public_layout_sha256,
    public_render,
    public_rule_from_name,
    public_transition,
)
from world_model_icl.json_io import read_json
from world_model_icl.paths import ensure_writable_output

ROOT = Path(__file__).resolve().parents[2]
RECIPE_INDEX = ROOT / "data/experiment_result/protocols/INDEX.json"
DISPLAY_SCALE = 6
COMMANDS = ("↑", "↓", "←", "→", "Wait")
DISPLACEMENT = {
    (-1, -1): "↖", (-1, 0): "↑", (-1, 1): "↗",
    (0, -1): "←", (0, 1): "→",
    (1, -1): "↙", (1, 0): "↓", (1, 1): "↘",
}
RIGHT = ((1, 0),) * 5
SCALE_ACTIONS = ((1, -1), (1, -1), (0, 1), (1, 1), (1, -1))
SCALE_VIEW = (17, 19, 32)
BEFORE_RGB = "#934b20"
AFTER_RGB = "#2A69D2"


@dataclass(frozen=True)
class Clip:
    setting: str
    seed: int
    rule: str
    title: str
    note: str
    start: tuple | KeyDoorState | DMControlState
    actions: tuple
    events: tuple[str, ...] = ("",) * 5
    display_crop: tuple[int, int, int] | None = None


def mechanism_clips():
    def mg(rule, title, note, start, actions, events=("",) * 5):
        return Clip("FINAL_MG_singles", 225000, rule, title, note, start, actions, events)

    return {
        "Single rules": [
            mg("repeat_3", "Repeat ×3", "Move up to three cells", (8, 1), (3, 3, 3, 3, 3)),
            mg("rotate_90", "Rotation 90°", "Clockwise action remap", (8, 4), (0, 3, 1, 2, 0)),
            mg("reflect_horizontal", "Horizontal reflection", "Swap left and right", (8, 10), (3, 3, 0, 2, 2)),
            mg("wind_south", "South wind", "Push south after command", (5, 11), (4, 3, 3, 2, 4)),
            mg("field_column_split", "Column-split field", "South on left, north on right",
               (6, 7), (4, 3, 3, 4, 3)),
            mg("bounce", "Wall bounce", "Collision reverses motion", (7, 3), (2, 3, 3, 1, 2),
               ("Rebound", "", "Rebound", "", "")),
            mg("row_gate", "Row gate", "Even rows block horizontal moves", (8, 4), (3, 1, 3, 0, 3),
               ("Gated", "", "", "", "Gated")),
        ],
        "Combined rules": [
            mg("rotate_90+wind_south", "Rotation + wind", "Rotate, then push south",
               (5, 12), (0, 0, 4, 1, 1)),
            mg("rotate_90+bounce", "Rotation + bounce", "Remapped action hits a wall",
               (7, 5), (0, 1, 3, 2, 2), ("Rebound", "", "", "", "")),
            mg("repeat_3+rotate_180+wind_south", "Repeat + rotation + wind", "×3, 180°, south wind",
               (8, 13), (3, 3, 4, 1, 2)),
            mg("rotate_180+wind_south+field_column_split+reflect_horizontal+row_gate",
               "Five-rule composition", "180°, wind, field, reflection, gate",
               (7, 14), (3, 0, 3, 0, 3), ("", "", "Gated", "", "Gated")),
        ],
    }


def c2d(setting, rule, title, note, start, actions=RIGHT, events=("",) * 5, display_crop=None):
    return Clip(setting, 21003000, rule, title, note, start, actions, events, display_crop)


def keydoor_and_continuous_clips():
    def native(setting, name, seed, start, actions, repeat):
        return [
            Clip(setting, seed, f"rot_p000+gain_{sign}400+damp_100", f"{name}, gain {label}4",
                 f"{repeat} simulator steps per action", DMControlState(start, start), actions)
            for sign, label in (("p", "+"), ("m", "−"))
        ]

    return {
        "KeyDoor": [
            Clip("FINAL_KD1", 225017, "repeat_1", "One key", "Ordinary motion",
                 KeyDoorState((4, 5)), (3, 0, 1, 3, 3),
                 ("Blocked", "Key 1", "", "Enter", "Cross")),
            Clip("FINAL_KD4", 225045, "rotate_180+reflect_horizontal+bounce",
                 "Two keys", "180°, reflection, bounce",
                 KeyDoorState((7, 4)), (0, 3, 3, 1, 2),
                 ("Key 1", "Enter", "Cross", "", "Key 2")),
        ],
        "Continuous2D": [
            c2d("STRICT_C2D/XSCALE", "scale_x_140", "Horizontal scaling", "Only the x component scales",
                (.34, .60), SCALE_ACTIONS, ("x ×1.4", "x ×1.4", "Vertical", "x ×1.4", "x ×1.4"),
                display_crop=SCALE_VIEW),
            c2d("STRICT_C2D/DRIFT", "drift_n_250", "North drift", "Drift persists at zero control", (.34, .60),
                ((1, 0), (1, 0), (0, 0), (0, 0), (0, 0)),
                ("", "", "Drift ↑", "Drift ↑", "Drift ↑"), display_crop=SCALE_VIEW),
            c2d("STRICT_C2D/FIELD", "field_rot_p60", "Local rotation", "60° clockwise on right half",
                (.36, .51), events=("", "", "Cross", "Turn", "Turn")),
            c2d("C2D_pairs_01", "rot_p40+scale_x_75", "Scaling + rotation",
                "Horizontal ×0.75, then 40°", (.26, .53)),
            c2d("C2D_triples_01", "rot_p40+scale_x_75+drift_n_150", "Scaling + rotation + drift",
                "Same pair plus a north drift", (.26, .53)),
        ],
        "Native continuous control": [
            *native("NATIVE_CNN/PointMass", "PointMass", 325000, (0., 0., 0., 0.),
                    ((.65, 0), (.65, 0), (0, 0), (-.65, 0), (-.65, 0)), 25),
            *native("NATIVE_CNN/Reacher", "Reacher", 337000, (.2, -.8, 0., 0.), ((.35, .20),) * 5, 12),
        ],
    }


def remaining_c2d_clips():
    vertical_and_diagonal = ((0, -1),) + ((1, 1),) * 4
    return {
        "Held-out parameters": [
            c2d("STRICT_C2D/XSCALE", "scale_x_50", "Horizontal contraction", "Only the x component halves",
                (.34, .60), SCALE_ACTIONS, ("x ×0.5", "x ×0.5", "Vertical", "x ×0.5", "x ×0.5"),
                display_crop=SCALE_VIEW),
            c2d("STRICT_C2D/DRIFT", "drift_e_250", "East drift", "Drift persists at zero control",
                (.34, .60), ((0, -1), (0, -1), (0, 0), (0, 0), (0, 0)),
                ("", "", "Drift →", "Drift →", "Drift →"), display_crop=SCALE_VIEW),
            c2d("STRICT_C2D/FIELD", "field_rot_m60", "Local rotation −60°", "Counterclockwise on right half",
                (.36, .51), events=("", "", "Cross", "Turn", "Turn")),
        ],
        "Two mechanisms": [
            c2d("C2D_pairs_02", "rot_m40+scale_y_75", "Y-scale + rotation", "Vertical ×0.75, then −40°",
                (.41, .63), vertical_and_diagonal),
            c2d("C2D_pairs_03", "rot_p40+drift_n_150", "Rotation + drift", "40° rotation, then north drift",
                (.26, .53), ((1, 0), (1, 0), (0, 0), (1, 0), (1, 0)),
                ("", "", "Drift ↑", "", "")),
            c2d("C2D_pairs_04", "field_rot_p20+scale_x_75", "X-scale + local rotation",
                "Horizontal ×0.75, 20° on right", (.38, .52), events=("", "", "Cross", "Turn", "Turn")),
            c2d("C2D_pairs_05", "field_rot_m20+drift_w_150", "Local rotation + drift",
                "West drift, −20° on right", (.40, .58), ((1, 0), (1, 0), (1, 0), (0, 0), (1, 0)),
                ("", "Cross", "Turn", "Drift", "")),
        ],
        "Three mechanisms": [
            c2d("C2D_triples_02", "rot_m40+scale_y_75+field_rot_p20", "Y-scale + two rotations",
                "Vertical ×0.75, −40°, then local 20°", (.41, .63), vertical_and_diagonal,
                ("", "", "", "Cross", "Turn")),
            c2d("C2D_triples_03", "rot_p40+field_rot_m20+drift_e_150", "Two rotations + drift",
                "40°, east drift, −20° on right", (.36, .52), events=("", "", "Cross", "Turn", "Turn")),
        ],
    }


def native_display_frames(environment, states):
    """Render the same camera and crop as the public two-frame observation."""
    size = 64 * DISPLAY_SCALE
    width = round(size * environment.camera_crop_zoom)
    height = round(size / 2 * environment.camera_crop_zoom)
    top = (height - size // 2) // 2
    left = (width - size) // 2
    physics = _prepare_dm_control(environment).physics.copy(share_model=False)
    try:
        visual = physics.model.vis.global_
        visual.offwidth = max(visual.offwidth, width)
        visual.offheight = max(visual.offheight, height)
        crop = (slice(top, top + size // 2), slice(left, left + size))
        point_geom = physics.model.name2id("pointmass", "geom") if environment.domain == "point_mass" else None
        images = {}
        centers = {}
        for state in states:
            for raw in (state.previous, state.current):
                if raw not in images:
                    _set_dm_control_state(physics, raw)
                    frame = physics.render(height=height, width=width, camera_id=environment.camera_id)
                    images[raw] = frame[crop].copy()
                    if point_geom is not None:
                        mask = physics.render(height=height, width=width,
                                              camera_id=environment.camera_id, segmentation=True)
                        pixels = np.argwhere(mask[crop][..., 0] == point_geom)
                        assert len(pixels), "the PointMass agent must be visible"
                        cy, cx = pixels.mean(axis=0)
                        centers[raw] = (cx, cy + size // 2)
        return (
            [np.concatenate((images[state.previous], images[state.current]), axis=0) for state in states],
            [centers.get(state.current) for state in states],
        )
    finally:
        physics.free()


def digest(rgb):
    return sha256(rgb.tobytes()).hexdigest()


def display_rgb(rgb, crop):
    image = np.moveaxis(rgb, 0, -1)
    factor = DISPLAY_SCALE
    if crop is not None:
        x, y, side = crop
        image = image[y:y + side, x:x + side]
        factor = 64 * DISPLAY_SCALE // side
    return image.repeat(factor, axis=0).repeat(factor, axis=1)


def agent_center(frame):
    pixels = np.argwhere(np.all(frame == AGENT_RGB, axis=-1))
    assert len(pixels), "the RGB tile must show the agent"
    cy, cx = pixels.mean(axis=0)
    return float(cx), float(cy)


def replay(clip, recipes):
    recipe = recipes[clip.setting]
    environment = public_environment_from_spec(clip.seed, recipe["resolved"]["data"])
    rule = public_rule_from_name(clip.rule, environment)
    states = [clip.start]
    for action in clip.actions:
        states.append(public_transition(environment, states[-1], action, rule))
    public_frames = [public_render(environment, state) for state in states]
    if isinstance(environment, DMControlEnvironment):
        frames, markers = native_display_frames(environment, states)
    else:
        frames = [display_rgb(rgb, clip.display_crop) for rgb in public_frames]
        markers = [agent_center(frame) for frame in frames]
    effects = list(clip.events)
    if isinstance(environment, np.ndarray):
        for index, (before, after) in enumerate(zip(states, states[1:])):
            dy, dx = np.subtract(after, before)
            if not effects[index]:
                steps = max(abs(dx), abs(dy))
                if not steps:
                    effects[index] = "Still"
                elif dy and dx and abs(dy) != abs(dx):
                    effects[index] = f"{'↑' if dy < 0 else '↓'}{abs(dy)} {'←' if dx < 0 else '→'}{abs(dx)}"
                else:
                    arrow = DISPLACEMENT[int(np.sign(dy)), int(np.sign(dx))]
                    effects[index] = arrow if dy and dx and steps == 1 else f"{arrow}{steps}"
    size = 64 * DISPLAY_SCALE
    assert len(states) == 6 and all(rgb.shape == (3, 64, 64) and rgb.dtype == np.uint8 for rgb in public_frames)
    assert all(frame.shape == (size, size, 3) and frame.dtype == np.uint8 for frame in frames)
    environment_hash = (
        sha256(json.dumps(asdict(environment), sort_keys=True).encode()).hexdigest()
        if isinstance(environment, (ContinuousLayout, DMControlEnvironment))
        else public_layout_sha256(environment)
    )
    record = {
        **asdict(clip),
        "recipe": recipe["config"],
        "recipe_sha256": recipe["config_sha256"],
        "environment_sha256": environment_hash,
        "states": [asdict(state) if is_dataclass(state) else state for state in states],
        "public_chw_rgb_sha256": [digest(rgb) for rgb in public_frames],
        "display_hwc_rgb_sha256": [digest(frame) for frame in frames],
        "display_agent_centers_xy": markers,
        "effect_labels": effects,
    }
    return frames, markers, record


def draw_motion(ax, current, previous=None):
    if previous is not None:
        ax.plot((previous[0], current[0]), (previous[1], current[1]), color=BEFORE_RGB, linewidth=.7)
        ax.plot(*previous, marker="o", markersize=2.5, markeredgewidth=.65,
                markeredgecolor=BEFORE_RGB, markerfacecolor="white", linestyle="none")
    ax.plot(*current, marker="o", markersize=2.2, markeredgewidth=.35,
            markeredgecolor="white", markerfacecolor=AFTER_RGB, linestyle="none")


def render_animation(fig, columns, row_positions, tile, target):
    fig.canvas.draw()
    base = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    width, height = fig.get_size_inches()
    xscale, yscale = base.width / width, base.height / height
    frames = []
    for index, column in enumerate(columns):
        frame = base.copy()
        draw = ImageDraw.Draw(frame, "RGBA")
        for y in row_positions:
            for future in columns[index + 1:]:
                draw.rectangle((
                    round(future * xscale), round((height - y - tile) * yscale),
                    round((future + tile) * xscale), round((height - y) * yscale),
                ), fill=(255, 255, 255, 200))
            pad = .018
            rect = (
                round((column - pad) * xscale), round((height - y - tile - pad) * yscale),
                round((column + tile + pad) * xscale), round((height - y + pad) * yscale),
            )
            draw.rectangle(rect, outline="#167C91", width=3)
        frames.append(frame)
    frames[0].save(target, format="PNG", save_all=True, append_images=frames[1:],
                   duration=[1050] * 5 + [1600], loop=0)


def render_panel(stem, groups, recipes, output):
    width, tile, row_pitch = 6.875, .60, .66
    height = .30 + .19 * len(groups) + row_pitch * sum(map(len, groups.values()))
    columns = np.linspace(1.48, width - tile - .026, 6)
    regular = FontProperties(fname=str(ROOT / "paper/fonts/SourceSans3-Regular.ttf"))
    semibold = FontProperties(fname=str(ROOT / "paper/fonts/SourceSans3-Semibold.ttf"))
    fig = plt.figure(figsize=(width, height), dpi=200, facecolor="white")
    ink, secondary, accent = "#1B2938", "#42566A", "#126477"

    def label(x, y, value, size, *, strong=False, color=ink, align="left"):
        fig.text(x / width, y / height, value, va="center", ha=align, fontsize=size,
                 fontproperties=semibold if strong else regular, color=color)

    label(.02, height - .11, "RULE / ENVIRONMENT", 7.2, strong=True, color=secondary)
    for index, column in enumerate(columns):
        label(column + tile / 2, height - .11, f"t = {index}", 7.8, strong=True, align="center")
    y = height - .22
    row_positions = []
    recorded_groups = {}
    motion_legend_drawn = False
    for group_name, clips in groups.items():
        label(.02, y - .07, group_name, 8.0, strong=True, color=accent)
        if group_name == "KeyDoor":
            label(1.48, y - .07, "Gold and purple keys  ·  Top-left badges show inventory  ·  Green doors are open",
                  7.1, color=secondary)
        motion_rows = [
            recipes[clip.setting]["resolved"]["data"]["benchmark"] == "continuous_2d" for clip in clips
        ]
        if any(motion_rows) and not motion_legend_drawn:
            label(1.48, y - .07, "○ Before action", 7.1, color=BEFORE_RGB)
            label(2.32, y - .07, "● After action", 7.1, color=AFTER_RGB)
            motion_legend_drawn = True
        y -= .19
        recorded_groups[group_name] = []
        for clip, show_motion in zip(clips, motion_rows, strict=True):
            frames, markers, record = replay(clip, recipes)
            recorded_groups[group_name].append(record)
            bottom = y - tile
            row_positions.append(bottom)
            label(.02, bottom + .35, clip.title, 8.3, strong=True)
            label(.02, bottom + .21, clip.note, 7.0, color=secondary)
            for index, (column, frame, marker) in enumerate(zip(columns, frames, markers, strict=True)):
                ax = fig.add_axes((column / width, bottom / height, tile / width, tile / height))
                ax.imshow(frame, interpolation="none")
                if show_motion:
                    previous = markers[index - 1] if index else None
                    draw_motion(ax, marker, previous)
                elif marker is not None:
                    for color, line_width in (("white", 1.05), (accent, .55)):
                        ax.add_patch(Circle(marker, DISPLAY_SCALE * 2.9, fill=False,
                                            edgecolor=color, linewidth=line_width))
                ax.set_axis_off()
            for index, action in enumerate(clip.actions):
                left = columns[index] + tile
                right = columns[index + 1]
                center = (left + right) / 2
                arrow_y = bottom + tile / 2
                arrow = FancyArrowPatch(((left + .105) / width, arrow_y / height),
                                        ((right - .105) / width, arrow_y / height),
                                        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6,
                                        linewidth=.7, color="#75889A", shrinkA=0, shrinkB=0)
                fig.add_artist(arrow)
                discrete = isinstance(action, int)
                command = COMMANDS[action] if discrete else f"({action[0]:g},{action[1]:g})".replace("-", "−")
                label(center, arrow_y + .12, command, 7.6 if discrete else 6.4,
                      strong=True, align="center")
                effect = record["effect_labels"][index]
                label(center, arrow_y - .125, effect, 7.0, color=accent, align="center")
            y -= row_pitch
    fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{stem}.png", dpi=600)
    render_animation(fig, columns, row_positions, tile, output / f"{stem}.apng")
    plt.close(fig)
    return recorded_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = ensure_writable_output(args.output)
    output.mkdir(parents=True, exist_ok=False)
    recipes = {}
    for recipe in read_json(RECIPE_INDEX)["models"]:
        recipes.setdefault(recipe["setting"], recipe)
    plt.rcParams["pdf.fonttype"] = 42
    panels = {
        "mg_rgb_transitions": mechanism_clips(),
        "kd_continuous_rgb_transitions": keydoor_and_continuous_clips(),
        "c2d_remaining_rgb_transitions": remaining_c2d_clips(),
    }
    traces = {name: render_panel(name, groups, recipes, output) for name, groups in panels.items()}
    (output / "ENVIRONMENT_TRANSITIONS.json").write_text(json.dumps({
        "scope": "Illustrative simulator rollouts for Appendix A",
        "environment_source_sha256": sha256((ROOT / "src/world_model_icl/environment.py").read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("numpy", "matplotlib", "dm-control", "mujoco")},
        "display_pixels": 64 * DISPLAY_SCALE,
        "export_png_dpi": 600,
        "panels": traces,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
