from types import SimpleNamespace

import torch


def test_material_summary_reads_actual_values_and_caches_until_randomization():
    from gogo_learn.dreamwaq.privileged_observations import (
        cache_material_properties, material_friction, material_restitution,
    )
    values = torch.tensor([[[0.6, 0.4, 0.0], [1.0, 0.8, 0.02]],
                           [[1.2, 0.9, 0.01], [0.8, 0.5, 0.03]]])
    calls = []
    def get_materials():
        calls.append(True)
        return values
    asset = SimpleNamespace(root_physx_view=SimpleNamespace(get_material_properties=get_materials), device="cpu")
    env = SimpleNamespace(scene={"robot": asset})
    torch.testing.assert_close(material_friction(env), torch.tensor([[0.8], [1.0]]))
    torch.testing.assert_close(material_restitution(env), torch.tensor([[0.01], [0.02]]))
    assert len(calls) == 1
    values[:, :, 0] = 0.7
    cache_material_properties(asset)
    torch.testing.assert_close(material_friction(env), torch.full((2, 1), 0.7))


def test_gain_ratios_follow_actuator_joint_mapping_and_nominal_gains():
    from gogo_learn.dreamwaq.privileged_observations import joint_gain_multipliers
    asset = SimpleNamespace(
        data=SimpleNamespace(default_joint_stiffness=torch.full((2, 4), 20.0),
                             default_joint_damping=torch.full((2, 4), 0.5)),
        actuators={
            "a": SimpleNamespace(joint_indices=torch.tensor([2, 0]),
                                 stiffness=torch.tensor([[18., 22.], [20., 20.]]),
                                 damping=torch.tensor([[0.55, 0.45], [0.5, 0.5]])),
            "b": SimpleNamespace(joint_indices=torch.tensor([1, 3]),
                                 stiffness=torch.tensor([[20., 18.], [22., 20.]]),
                                 damping=torch.full((2, 2), 0.5)),
        },
    )
    env = SimpleNamespace(scene={"robot": asset})
    torch.testing.assert_close(joint_gain_multipliers(env, "stiffness"),
                               torch.tensor([[1.1, 1., .9, .9], [1., 1.1, 1., 1.]]))
    torch.testing.assert_close(joint_gain_multipliers(env, "damping"),
                               torch.tensor([[.9, 1., 1.1, 1.], [1., 1., 1., 1.]]))
