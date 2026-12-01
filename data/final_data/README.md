# Optional replay inputs

Use `wm-icl reproduce --id <id> --inputs` to identify the archived RGB datasets,
weights, and manifests for a recorded run. Restore them at the listed paths.
`wm-icl verify --artifacts` checks the complete archive by path and size.
`wm-icl verify --deep` also checks its SHA-256 digests.

The paper, measured summaries, and figure inputs are included in the checkout.
[Reproduction guide](../../docs/reproduction.md)
