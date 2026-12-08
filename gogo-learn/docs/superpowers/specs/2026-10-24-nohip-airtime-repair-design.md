# A1 no-hip / omnidirectional airtime continuation

User approved removing hip penalties, 30% flat terrain, airtime fixes, and resuming model60499 for500 updates on2026-10-24. The previous discussion established the pure-yaw gate and negative short-flight touchdown issues. Implementation choices below resolve those approved issues without a new confirmation gate.

## Behavior

Use an opt-in `omnidirectional_positive` airtime mode. At touchdown each foot earns `clamp(last_air_time -0.20,0,0.15)`. Thus reward saturates at0.35s, ordinary0.24–0.26s expert flights earn positive reward, short flights never produce negative rewards, and persistent contact earns zero. Enable when planar command norm>0.05m/s or absolute yaw command>0.10rad/s. Zero commands remain disabled. Use a small first-contact time comparison tolerance, max(1e-6,step_dt*1e-4), to tolerate float32 timer rounding without bridging one physics step. Weight remains1.0. This rewards flight time, not geometric foot clearance.

Disable posture_hip_excess, rear_hip_limit, hip_joint_deviation, standing_hip_joint_deviation and pace_hip_abduction_symmetry for the new run. Keep hip diagnostics independent of whether a hip reward is installed. Height floor and adaptive body-height/orientation/XY-angular costs retain the60499 run's terrain/recovery gating. Keep action, observation/history, motor dynamics and startup zero-offset distribution.

Flat proportion0.30; distribute0.70 across non-flat families with existing relative weights, retaining variable stair treads. Simple terrain X envelope[-2,2], complex[-1,1.2], other command ranges unchanged.

Changing flat allocation shifts terrain-family column boundaries. Resume retains saved numeric column IDs and terrain levels on the200-column grid; some columns now represent a different terrain family. This is the intended distribution change, not preservation of the old physical terrain-family assignment. Validate the actual new generator and environment allocation.

Keep earlier launch defaults available; explicit switches select repaired airtime, no-hip and flat ratio for this continuation. Resume60499 including actor/critic/CENet/AMP and optimizer/curriculum state,500updates,4096envs,save interval20. AMP remains task0.8/style0.2, coefficient0.5, same expert manifest.

## Verification and handoff

Preserve code revision6429155 and source60499/configs before changes. Add failing behavioral tests for directional command gating, nonnegative short touchdown, expert-duration positive reward, saturation, contact-only credit, body selection, tolerance and invalid configuration. Verify hip diagnostics survive disabling hip costs and legacy defaults remain unchanged. Run focused existing regressions, launcher dry-run and independent review before launch.

After launch inspect actual saved reward configuration, terrain allocation and model contracts; confirm finite events and changed finite checkpoint tensors with progressed optimizer steps. Provide the exact filtered TensorBoard URL and executable run-specific CPU inference command. Startup verification does not establish that drag or lateral recovery has improved; controlled post-training evaluation remains necessary. No scheduled monitor.
