"""Render the repository's RGB examples, results summary, and local badges."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import LogLocator, MaxNLocator

from frozen_plot_sources import read_csv
from render_environment_transitions import (
    RECIPE_INDEX, ROOT, keydoor_and_continuous_clips, mechanism_clips, replay,
)
from world_model_icl.json_io import read_json
from world_model_icl.paths import ensure_writable_output


BLUE = "#3A55AD"
TEAL = "#10786F"
INK = "#172438"
MUTED = "#485E72"
NAVY = "#0E192B"
LIGHT = "#F3F6FC"


def render_transitions(output):
    recipes = {}
    for row in read_json(RECIPE_INDEX)["models"]:
        recipes.setdefault(row["setting"], row)
    appendix = read_json(ROOT / "paper/provenance/ENVIRONMENT_TRANSITIONS.json")["panels"]
    mg = mechanism_clips()["Single rules"]
    environments = keydoor_and_continuous_clips()
    examples = [
        ("MechanismGrid", "90° clockwise rotation", "Up", "#A9BFFF",
         mg[1], 0, "mg_rgb_transitions", "Single rules"),
        ("KeyDoor", "Pick up a key", "Up", "#F3D396",
         environments["KeyDoor"][0], 1, "kd_continuous_rgb_transitions", "KeyDoor"),
        ("Continuous2D", "Horizontal scale ×1.40", "(1, −1)", "#94DFCC",
         environments["Continuous2D"][0], 0, "kd_continuous_rgb_transitions", "Continuous2D"),
    ]
    fig = plt.figure(figsize=(12, 3.9), facecolor=NAVY)
    fig.text(.038, .851, "How dynamics change an action", color="white", fontsize=27, weight="semibold")
    fig.text(.038, .773, "True RGB observations before and after one command",
             color="#BACCE2", fontsize=13)

    for col, (name, rule, command, accent, clip, step, panel, group) in enumerate(examples):
        frames, markers, record = replay(clip, recipes)
        original = next(r for r in appendix[panel][group] if r["rule"] == clip.rule)
        if record["display_hwc_rgb_sha256"] != original["display_hwc_rgb_sha256"]:
            raise ValueError(f"{name} replay differs from the recorded appendix frames")
        x = .035 + .313 * col
        fig.add_artist(FancyBboxPatch(
            (x, .075), .298, .615, transform=fig.transFigure,
            boxstyle="round,pad=0.005,rounding_size=0.012",
            facecolor="#19283E", edgecolor="#354963", linewidth=.85, zorder=-1,
        ))
        fig.text(x + .018, .596, name, color="white", fontsize=16.5, weight="semibold")
        fig.text(x + .018, .531, rule, color=accent, fontsize=12.5)
        after_label = "After · key held" if name == "KeyDoor" else "After"
        for index, (offset, label) in enumerate(((.019, "Before"), (.181, after_label))):
            ax = fig.add_axes([x + offset, .174, .102, .326])
            ax.imshow(frames[step + index], interpolation="nearest")
            if name == "Continuous2D" and index == 1:
                previous, current = markers[step:step + 2]
                ax.plot((previous[0], current[0]), (previous[1], current[1]), color="#A35222", linewidth=1)
                ax.add_patch(Circle(previous, 16, facecolor="white", edgecolor="#A35222", linewidth=1.1))
            ax.add_patch(Circle(markers[step + index], 18, fill=False,
                                edgecolor="#C5652B" if index == 0 else "#326DDB", linewidth=1.4))
            ax.axis("off")
            fig.text(x + offset + .051, .107, label, ha="center", color="#D1DEEF", fontsize=10.5)

        fig.text(x + .151, .415, command, ha="center", color="white", fontsize=9.5)
        fig.text(x + .151, .304, "→", ha="center", color=accent, fontsize=20)

    fig.savefig(output / "context-transitions.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_gains(output):
    context = read_csv(ROOT / "data/experiment_result/tables/scaling_core/context_gain.csv")
    fig = plt.figure(figsize=(12, 4.6), facecolor=LIGHT)
    fig.text(.037, .890, "The value of 256 context records", color=INK, fontsize=25, weight="semibold")
    fig.text(.037, .824, "Test performance gain over zero context at the same compute budget",
             color=MUTED, fontsize=12.5)
    axes = [fig.add_axes([x, .15, .375, .56], facecolor="white") for x in (.092, .586)]
    for ax, title, label in zip(axes, ("Successor-state prediction", "Learned navigation"),
                                ("Accuracy gain (pp)", "Success-rate gain (pp)")):
        ax.set_title(title, loc="left", fontsize=14, pad=10, color=INK, weight="semibold")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel("Pretraining compute (FLOPs)", fontsize=11, color=MUTED)
        ax.set_ylabel(label, fontsize=11, color=MUTED)
        ax.grid(axis="y", color="#DCE6EF", linewidth=.7)
        ax.axhline(0, color="#A6B7C9", linewidth=.8, zorder=1)
        ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=3)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = []
    for env, label, color, marker, count in (
        ("MG", "MechanismGrid", BLUE, "o", 14),
        ("KD", "KeyDoor", TEAL, "s", 12),
    ):
        prediction = sorted(
            (r for r in context if r["environment"] == env and int(r["K"]) == 256),
            key=lambda r: float(r["actual_C"]),
        )
        assert len(prediction) == count and all(r["split"] == "test" for r in prediction)
        nav = read_csv(ROOT / f"paper/figures/navigation_{env.lower()}_compute.csv")
        compute = [float(r["actual_C"]) for r in prediction]
        assert compute == [float(r["actual_C"]) for r in nav]
        values = [
            [float(r["accuracy_gain_pp"]) for r in prediction],
            [float(r["scalar_K256"]) - float(r["scalar_K0"]) for r in nav],
        ]
        for ax, ys in zip(axes, values):
            ax.plot(compute, ys, color=color, marker=marker, markersize=3.7, linewidth=1.7)
        handles.append(Line2D([], [], color=color, marker=marker, markersize=4, label=label))

    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.978, .942),
               frameon=False, ncol=2, fontsize=11, labelcolor=INK)
    fig.savefig(output / "context-gains.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_badges(output):
    badges = [
        ("arxiv", "arXiv 2611.38657", "#B04762", "#FFEEF4", 158, "M5 15 11 4m-5 0h8M3 15h8"),
        ("paper", "Paper PDF", "#415AA8", "#EDF2FF", 115, "M5 2h6l3 3v11H5zm6 0v4h3M7 9h5m-5 3h5"),
        ("quickstart", "Quickstart", "#12786E", "#E8FAF5", 115, "M2 3h14v12H2zm3 4 2 2-2 2m4 0h4"),
        ("results", "Results", "#6250A3", "#F3EFFF", 100, "M3 3v12h13M6 12V8m4 4V5m4 7V3"),
        ("citation", "BibTeX", "#835B21", "#FFF5E2", 96, "M7 5H4v5h3V5m7 0h-3v5h3V5M7 10l-2 3m9-3-2 3"),
    ]
    for name, label, accent, background, width, icon in badges:
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="32" viewBox="0 0 {width} 32" role="img" aria-label="{label}">
  <title>{label}</title>
  <rect x=".5" y=".5" width="{width-1}" height="31" rx="8" fill="{background}" stroke="{accent}" stroke-opacity=".45"/>
  <rect x="5" y="5" width="22" height="22" rx="5" fill="{accent}"/>
  <path d="{icon}" transform="translate(7 7)" fill="none" stroke="white" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="34" y="20.5" font-family="system-ui, Arial, sans-serif" font-size="12.2" font-weight="650" fill="#172438">{label}</text>
</svg>
'''
        (output / f"badge-{name}.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = ensure_writable_output(parser.parse_args().output)
    output.mkdir(parents=True, exist_ok=False)
    for font in sorted((ROOT / "paper/fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Source Sans 3", "DejaVu Sans"]})
    render_transitions(output)
    render_gains(output)
    render_badges(output)
    print(output)


if __name__ == "__main__":
    main()
