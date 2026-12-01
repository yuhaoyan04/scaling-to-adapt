# Results used in the paper

| Result block | Files |
| --- | --- |
| In-context learning and matched retrieval baseline | [Core measurements](tables/icl_core/) and [per-seed measurements](tables/icl/) |
| Fixed-compute allocation and navigation | [Scaling tables](tables/scaling_core/) |
| Fits to the selected models | [Fit equations](../../paper/tables/scaling_fit_formulas.tex) and [fit errors](../../paper/tables/scaling_fit_errors.tex) |
| Prediction on the lowest-training-loss models | [Train, val, and test prediction results](provenance/SCALING_STRICT_MINIMUM_ACCURACY.json) |
| Training trajectories and representation checks | [Scaling diagnostics](tables/scaling_diagnostics/) |
| Confirmation studies and loss forecasts | [Supporting scaling studies](tables/scaling_support/) |

The manuscript plots and tables use the same 14 MechanismGrid budgets as the
main paper. The omitted MG budget was $1.236\times10^{12}$ nominal FLOPs.
KeyDoor retains all 12 budgets. The scaling records label the previously
inspected test split `development`. Separate confirmation and forecast studies
retain their own models and query sets.

## Figures C.5 and C.6

Figure C.5 contains 420 MechanismGrid navigation points across 14 compute
budgets, three planners, and ten context lengths. Each point uses the same 320
test tasks. The audit records which points come from the original measurements,
matching archived results, and re-evaluations of the same frozen models on the
same tasks. The episode records cover the original $K=0,64,256$.

- [MechanismGrid plot inputs](../../paper/figures/mg_navigation_contexts.csv)
- [C.5 verification](../../paper/provenance/MG_NAVIGATION_CONTEXT_VERIFICATION.json)
- [Original episode records](navigation/mg/)
- [Figure C.5](../../paper/figures/mg_primary_navigation.pdf)

Figure C.6 contains 360 KeyDoor points across 12 budgets, with the same three
planners and ten context lengths.

- [KeyDoor plot inputs](tables/scaling_core/KD_selected.csv)
- [Figure C.6](../../paper/figures/kd_primary_navigation.pdf)

For plot commands and run selection, see the [paper build guide](../../paper/README.md#rebuild-plots) and [reproduction guide](../../docs/reproduction.md).
