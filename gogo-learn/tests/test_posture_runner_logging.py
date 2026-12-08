from contextlib import redirect_stdout
import io
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPOnPolicyRunner


@pytest.mark.parametrize('fast', ['0', '1'])
def test_posture_snapshot_from_last_rollout_step_reaches_tensorboard(fast):
    runner = DreamWaQAMPOnPolicyRunner.__new__(DreamWaQAMPOnPolicyRunner)
    runner.device = 'cpu'
    runner.num_steps_per_env = 24
    runner.env = NS(num_envs=2)
    runner.gpu_world_size = 1
    runner.tot_timesteps = 0
    runner.tot_time = 0.
    runner.alg = NS(policy=NS(action_std=torch.ones(12)), learning_rate=.001)
    written = {}
    runner.writer = NS(add_scalar=lambda key, value, step: written.update({key: float(value)}))
    runner.logger_type = 'tensorboard'
    key = 'Posture/complex/added_gate_max'
    locs = dict(ep_infos=[{'Episode_Reward/tracking': .5}, {key: torch.tensor(0.)}],
                loss_dict={}, collection_time=1., learn_time=1., rewbuffer=[], lenbuffer=[],
                it=5, tot_iter=10, start_iter=0, num_learning_iterations=10)
    with patch.dict(os.environ, {'GOGO_FAST_TRAINING_DIAGNOSTICS': fast}), redirect_stdout(io.StringIO()):
        runner.log(locs)
    assert key in written
    assert written[key] == 0.
