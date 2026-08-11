# Recovered GraphWM sources

This directory preserves GraphWM-related source files that previously lived in
the separate `future_inverse_dynamics` project. It is an audit/archive area,
not the maintained runtime implementation. New code should import
`graph_world_model` from `src/` and use the entry points under `scripts/`.

Recovered material includes:

- the original `robocasa_graph` implementation;
- RoboCasa365 preprocessing code;
- experiment notes, tests, and paper drafts;
- `patches/legacy_diffusion_policy_worktree.patch`, which captures local
  changes made to the old nested diffusion-policy checkout.

The full nested upstream repository was not copied into Git. Embedded Git
repositories are not portable as ordinary files and duplicate upstream source.
Use `scripts/setup/bootstrap_third_party.sh` to restore pinned dependencies.
The legacy patch is retained only for comparison or selective recovery.

Datasets, caches, checkpoints, and generated videos were intentionally not
moved here; they remain reproducible artifacts and are excluded by `.gitignore`.
