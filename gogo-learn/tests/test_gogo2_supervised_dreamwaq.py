from pathlib import Path

import torch

from gogo_learn.gogo2.supervised_dreamwaq import (
    REFERENCE_CAPS,
    load_reference,
    targets_to_actions,
)

REFERENCE = Path(__file__).resolve().parents[1] / "assets/gogo2/supervised_reference.npz"


def test_requested_reference_covers_six_signed_directions_and_standing():
    reference = load_reference(REFERENCE, device="cpu")
    caps = torch.tensor(REFERENCE_CAPS)
    commands = torch.cat((torch.diag(caps), -torch.diag(caps), torch.zeros(1, 3)))
    sample = reference.sample(commands, torch.full((7,), 0.25))
    torch.testing.assert_close(reference.caps, torch.tensor([0.12, 0.048, 0.5]))
    assert sample["frequency"][:6].min() > 0
    torch.testing.assert_close(sample["q"][-1], reference.stand_q)
    assert (sample["q"][:6] != reference.stand_q).any(dim=1).all()


def test_action_conversion_uses_articulation_offset_and_scale():
    target = torch.tensor([[0.25, -0.1]])
    offset = torch.tensor([[0.05, 0.02]])
    scale = torch.tensor([[0.2, 0.1]])
    torch.testing.assert_close(targets_to_actions(target, offset, scale), torch.tensor([[1.0, -1.2]]))
