# Model60499 independent AMP continuation

User-approved run: resume model60499 with optimizer state for1500 additional updates,
1024 environments, seed42. Final reward is0.8*task+0.7*AMP (independent coefficients,
not normalized); preserve existing AMP internal coefficient0.5 and dt0.02.

Retain no hip posture penalties,30%flat, positive omnidirectional touchdown airtime,
simple-terrain posture costs and complex-terrain/recovery release gates. Fix newest-first
contact history selection before launch; no actuator/observation contract changes.

Steps: backup HEAD38b51b4 and source checkpoint; add failing reward-storage and
contact-history tests; implement opt-in weighted mode without changing legacy defaults;
run focused regressions and independent review; commit; launch; inspect saved configs,
resumed optimizer steps, finite checkpoints and event metrics; open filtered TensorBoard
and provide exact-run CPU WASD inference helper. No scheduled completion monitoring.

Environment count differs from source4096: restore/resample curriculum appropriately,
never claim exact per-environment terrain restoration. Expected final checkpoint61998.
Startup verification does not establish improved gait or recovery performance.
