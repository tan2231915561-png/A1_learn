from pathlib import Path

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.model import DreamWaQActorCritic
from gogo_learn.gogo2.gait_clock import advance_reference_gait, gait_actor_input
from gogo_learn.gogo2.supervised_dreamwaq import load_reference

REFERENCE = Path(__file__).resolve().parents[1] / "assets/gogo2/supervised_reference.npz"


def test_clock_uses_previous_command_for_elapsed_tick_and_resets_at_stop():
    reference = load_reference(REFERENCE, "cpu")
    caps = reference.caps
    phase = torch.tensor([0.99, 0.6, 0.0, 0.4])
    effective = torch.tensor([[0.06, 0., 0.], [0.001, 0., 0.], [0., 0., 0.], [0.06, 0., 0.]])
    requested = torch.tensor([[0.06, 0., 0.], [0., 0., 0.], [-0.12, 0., 0.], [-0.06, 0., 0.]])
    next_phase, next_command = advance_reference_gait(phase, effective, requested, caps, .02)
    expected = (phase + reference.sample(effective, phase)["frequency"] * .02).remainder(1.)
    expected[1:3] = 0.
    torch.testing.assert_close(next_phase, expected)
    torch.testing.assert_close(next_command[:, 0], torch.tensor([0.06, 0., -0.0096, 0.0504]))


def test_actor_phase_is_separate_from_cenet_and_retained_in_export():
    physical = torch.randn(1, 270).expand(2, -1).clone()
    critic = torch.randn(1, 125).expand(2, -1).clone()
    caps = torch.tensor([.12, .048, .50])
    commands = torch.tensor([[.06, 0., 0.], [.06, 0., 0.]])
    phase = torch.tensor([0., .5])
    condition = gait_actor_input(phase, commands, caps, expose_phase=True)
    obs = TensorDict({"policy": physical, "critic": critic, "gait_command": condition}, [2])
    model = DreamWaQActorCritic(
        obs, {"policy": ["policy", "gait_command"], "critic": ["critic"]}, 12,
        current_obs_dim=45, history_includes_current=True, actor_obs_term_dims=[3,3,3,12,12,12],
        actor_conditioning_group="gait_command",
    ).eval()
    actions = model.act_inference(obs)
    assert not torch.allclose(actions[0], actions[1])
    torch.testing.assert_close(model._last_actor_input["velocity"][0], model._last_actor_input["velocity"][1])
    torch.testing.assert_close(model.evaluate(obs)[0], model.evaluate(obs)[1])
    packed = torch.cat((physical, condition), dim=-1)
    torch.testing.assert_close(torch.jit.script(model.actor)(packed), actions)
    zero_condition = gait_actor_input(phase, commands, caps, expose_phase=False)
    torch.testing.assert_close(zero_condition[0], zero_condition[1])


def test_expanded_clock_preserves_old_rates_and_advances_faster_at_new_cap():
    caps = torch.tensor([0.12, 0.048, 0.50])
    expanded = caps * 1.25
    commands = torch.stack((torch.tensor([0.12, 0., 0.]), torch.tensor([0.15, 0., 0.]),
                            torch.tensor([0., -0.06, 0.]), torch.tensor([0., 0., 0.625])))
    phase = torch.full((4,), 0.5)
    next_phase, effective = advance_reference_gait(
        phase, commands, commands, caps, 0.02, command_caps=expanded
    )
    torch.testing.assert_close(effective, commands)
    torch.testing.assert_close((next_phase - phase) / 0.02, torch.tensor([1.25, 1.425, 1.425, 1.425]))
    condition = gait_actor_input(next_phase, effective, caps, expose_phase=True)
    torch.testing.assert_close(condition[:, :3], commands / caps)
    torch.testing.assert_close(condition[:, 3:].norm(dim=1), torch.ones(4))
    _, clipped = advance_reference_gait(phase, commands, commands * 2, caps, 0.02, command_caps=expanded)
    expected = commands.clone()
    expected[0, 0] += 0.0096
    torch.testing.assert_close(clipped, expected)
