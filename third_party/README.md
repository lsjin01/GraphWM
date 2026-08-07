# External implementations

Large upstream implementations are not copied into the main Git history.
Their repository and validated revision are recorded in `THIRD_PARTY.lock`.

The standalone target is:

- core graph/world-model code installs from this repository alone;
- RoboCasa and Robosuite are adapters selected through environment variables;
- VLA backends are optional external dependencies;
- no backend is resolved through `future_inverse_dynamics`.

Restore all pinned checkouts and the validated diffusion-policy modifications:

```bash
scripts/setup/bootstrap_third_party.sh
```

`patches/diffusion_policy.patch` contains the tracked-code changes, and
`patches/diffusion_policy_overlay/` contains new task configurations.
