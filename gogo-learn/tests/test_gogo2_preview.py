"""Passive preview must really release the joints and allow settling on the floor."""
from types import SimpleNamespace as NS


def test_normal_preview_disables_resets_without_changing_motor_settings():
    from gogo_learn.gogo2.preview import configure_preview
    actuator = NS(stiffness=0.2, damping=0.01, effort_limit_sim=0.73549875)
    cfg = NS(scene=NS(robot=NS(actuators={'legs': actuator})),
             terminations=NS(base_contact=object(), time_out=object()))
    configure_preview(cfg)
    assert actuator.stiffness == 0.2
    assert actuator.damping == 0.01
    assert actuator.effort_limit_sim == 0.73549875
    assert cfg.terminations.base_contact is None
    assert cfg.terminations.time_out is None


def test_passive_mode_removes_drives_and_automatic_resets():
    from gogo_learn.gogo2.preview import configure_passive_preview
    actuator = NS(stiffness=5.0, damping=0.1, effort_limit_sim=0.73549875)
    cfg = NS(scene=NS(robot=NS(actuators={'legs': actuator})),
             terminations=NS(base_contact=object(), time_out=object()))
    configure_passive_preview(cfg)
    assert actuator.stiffness == 0.0
    assert actuator.damping == 0.0
    assert actuator.effort_limit_sim == 0.0
    assert cfg.terminations.base_contact is None
    assert cfg.terminations.time_out is None
