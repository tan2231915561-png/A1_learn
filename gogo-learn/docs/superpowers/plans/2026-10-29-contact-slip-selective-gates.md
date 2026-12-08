# Selective contact-slip recovery gates

User request: commit the current state, then temporarily disable total-tilt and absolute vertical-velocity gates for contact-foot-slip cost to make actual loaded-foot sliding remain penalized on complex terrain.

Baseline commit: `42424b7` (A1 heading inference and held-key control baseline), created before any reward changes. Baseline verification: 74 tests and 76 subtests passed. Existing unrelated changes were preserved.

Implementation: add keyword-only selection of tilt and vertical-velocity components to the shared recovery gate, with both defaults true for existing posture rewards. Only contact_foot_slip defaults these two selectors to false, and exposes parameters to restore either component. Keep angular XY taper, episode-start exclusion, push recovery grace, movement/contact thresholds, world XY speed deadband, terrain scaling and reward weight unchanged. No training launch or checkpoint change is part of this request.

- [x] Commit the pre-change code state.
- [x] Observe failing tests for tilted and vertically moving loaded feet; independently restore either gate.
- [x] Implement optional components with original defaults for all other callers.
- [x] Verify contact-slip behavior and all existing posture, command and inference regression tests.
- [x] Record final changes and validation.

Acceptance: tilted and vertically moving slipping feet still have nonzero cost if angular/start/push gates permit it; unloaded and stationary feet remain free; original angular taper and time gates still work; enabling both selectors reproduces the prior slip recovery gate; posture rewards retain prior defaults.

Observed RED: 5 failing / 8 passing slip cases before implementation. GREEN: 23 slip/posture tests passed, then the complete focused suite passed 78 tests and 76 subtests; git diff --check passed. Cases cover complex terrain, both signs of vertical velocity, tilted loaded-foot slip, angular taper, reset boundary, push grace, independent restoration, no-contact/no-slip and all prior posture defaults.

Reward parameters: `use_tilt_gate=False`, `use_vertical_velocity_gate=False` in contact_foot_slip. Set either to true to restore it. The shared recovery_gate defaults both to true. Contact deadband0.03m/s, vertical force threshold5N, complex scale0.25 and all configured reward weights are unchanged. Only reward code/tests and this plan changed after baseline; no training or policy checkpoint was changed or launched. Historical frozen experiment receipts remain unchanged and describe the pre-change code; future training must bind the new reward code revision rather than rewrite those receipts.
