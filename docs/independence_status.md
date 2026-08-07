# Project independence status

## Definition of done

`graph_world_model` is independent when a fresh checkout can install the core
package, build a scene-task graph, train/reload the world model, and run the
documented VLA adapters without importing `future_inverse_dynamics` or relying
on a user-specific absolute path.

Datasets, simulator assets, pretrained weights, and upstream VLA repositories
remain external because they are too large for source control. Their paths and
versions must be explicit and reproducible.

## Started in this migration

- initialized a source-control-safe repository layout;
- excluded datasets, checkpoints, caches, outputs, runtime overlays, and
  generated videos from Git;
- added `.env.example` as the machine-path contract;
- added `graph_world_model.paths` for environment-based path resolution;
- removed the server-specific default dataset path from the package CLI;
- introduced an upstream dependency lock manifest.

## Resolved

- executable code and tests contain no `future_inverse_dynamics` reference;
- executable code and configuration contain no user-specific absolute path;
- graph tests use a project-owned PrepareCoffee fixture;
- upstream VLA revisions are pinned, and diffusion-policy modifications are
  preserved as a validated patch plus overlay;
- editable installation and import pass without `PYTHONPATH`;
- generated data, videos, checkpoints and caches are excluded from Git.

## Remaining artifact work

Large pretrained checkpoints remain external by design. Before publishing a
release, add provenance and SHA256 manifests for the exact weights used in each
reported experiment. This does not block source-code independence.

Run the audit at any time:

```bash
scripts/utils/audit_standalone_dependencies.sh
```

The audit must report `STATUS: STANDALONE`.
