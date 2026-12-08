"""gogo2 task registrations; importing this module never replaces an A1 task."""
import gymnasium as gym
from isaaclab_ext.a1_locomotion import _register_dreamwaq_rsl_rl_classes

_register_dreamwaq_rsl_rl_classes()
for _terrain, _cls in (('Flat', 'Gogo2FlatEnvCfg'), ('Rough', 'Gogo2RoughEnvCfg')):
    gym.register(
        id=f'Gogo2-DreamWaQ-{_terrain}-v0',
        entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={'env_cfg_entry_point': f'{__name__}.env_cfg:{_cls}',
                'rsl_rl_cfg_entry_point': f'{__name__}.env_cfg:Gogo2RunnerCfg'},
    )

gym.register(
    id="Gogo2-DreamWaQ-Supervised-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Gogo2SupervisedFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.env_cfg:Gogo2SupervisedRunnerCfg",
    },
)


for _task, _entry in (
    ("Gogo2-DreamWaQ-Supervised-Phase-Flat-v0", "Gogo2PhaseFlatEnvCfg"),
    ("Gogo2-DreamWaQ-Supervised-ZeroPhase-Flat-v0", "Gogo2ZeroPhaseFlatEnvCfg"),
    ("Gogo2-DreamWaQ-Expanded-Phase-Flat-v0", "Gogo2ExpandedPhaseFlatEnvCfg"),
):
    gym.register(
        id=_task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{_entry}",
            "rsl_rl_cfg_entry_point": f"{__name__}.env_cfg:Gogo2PhaseRunnerCfg",
        },
    )
