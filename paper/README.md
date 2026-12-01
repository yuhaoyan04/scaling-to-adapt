# Figures and tables

The 30-page preprint contains the manuscript and appendix. This folder
contains the paper's figure assets and the inputs used to redraw them.
[arXiv record](https://arxiv.org/abs/2611.38657) · [Paper PDF](https://arxiv.org/pdf/2611.38657)

| Resource | Location |
| --- | --- |
| Paper figures and plot inputs | [Figures](figures/) |
| Source rows for the typeset tables | [Tables](tables/) |
| Checks against the reported results | [Result audit](provenance/PAPER_RESULT_AUDIT.json) |

## Rebuild plots

The plot scripts read the measured result packet and create fresh output
directories. Run them from the repository root after installing the Python
package. [Result files and evaluation scope](../data/experiment_result/README.md)

```bash
bash scripts/rebuild_figures.sh
```

To rebuild just one group, run its renderer directly.

```bash
python paper/tools/render_primary_scaling_context.py --output data/runs/scaling_context
python paper/tools/render_scaling_current.py --output data/runs/scaling_prediction
python paper/tools/render_scaling_appendix.py --output data/runs/scaling_appendix
python paper/tools/render_appendix_layout.py --output data/runs/appendix_tables
python paper/tools/render_icl_evidence.py --output data/runs/icl_figures
```

## Environment transition figures

Figures A.1–A.3 show six consecutive RGB observations per row. The animated
companions highlight the current step across the rows. KeyDoor's gold and
purple squares in the upper-left margin show the keys held by the agent.

| Figure | Print PDF | 600 dpi PNG | Animated PNG |
| --- | --- | --- | --- |
| A.1 · MechanismGrid | [PDF](figures/mg_rgb_transitions.pdf) | [PNG](figures/mg_rgb_transitions.png) | [Animation](figures/mg_rgb_transitions.apng) |
| A.2 · KeyDoor and continuous control | [PDF](figures/kd_continuous_rgb_transitions.pdf) | [PNG](figures/kd_continuous_rgb_transitions.png) | [Animation](figures/kd_continuous_rgb_transitions.apng) |
| A.3 · Additional Continuous2D settings | [PDF](figures/c2d_remaining_rgb_transitions.pdf) | [PNG](figures/c2d_remaining_rgb_transitions.png) | [Animation](figures/c2d_remaining_rgb_transitions.apng) |

The transition manifest records the simulator configuration, seeds, commands,
states, and RGB digests. [Transition manifest](provenance/ENVIRONMENT_TRANSITIONS.json)

With the `public-control` dependencies installed, regenerate the figures into
a fresh directory. [Simulator setup](../docs/reproduction.md#install-and-run-the-small-example)

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl python paper/tools/render_environment_transitions.py --output data/runs/appendix_dynamics
```

## Regenerate the README graphics

The RGB cards replay the corresponding examples in Appendix A and check their
frame hashes against the paper's transition manifest. The results graphic
uses the paper's prediction and navigation inputs. The badges are local
files linked to the same repository.

```bash
python paper/tools/render_readme_assets.py --output data/runs/readme-assets
```

This writes the PNG graphics and SVG badges into a fresh directory. Review the
exports before updating [docs/assets](../docs/assets/).
