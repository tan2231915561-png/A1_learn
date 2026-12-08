"""Preview settings only; do not change the robot's authored mechanical limits."""


def configure_preview(cfg):
    """Disable episode resets while preserving the selected motor settings."""
    for name in vars(cfg.terminations):
        if not name.startswith('_'):
            setattr(cfg.terminations, name, None)


def configure_passive_preview(cfg):
    """Release every motor and let the robot settle without a contact-triggered reset."""
    configure_preview(cfg)
    for actuator in cfg.scene.robot.actuators.values():
        actuator.stiffness = 0.0
        actuator.damping = 0.0
        actuator.effort_limit_sim = 0.0
