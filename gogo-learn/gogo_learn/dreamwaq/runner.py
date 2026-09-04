"""RSL-RL runner extension for resumable DreamWaQ training."""

from __future__ import annotations

import torch

from rsl_rl.runners import OnPolicyRunner


class DreamWaQOnPolicyRunner(OnPolicyRunner):
    """Save and restore the second Adam state used by CENet."""

    def save(self, path: str, infos=None):
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        cenet_optimizer = getattr(self.alg, "cenet_optimizer", None)
        if cenet_optimizer is not None:
            saved_dict["cenet_optimizer_state_dict"] = cenet_optimizer.state_dict()
        if getattr(self.alg, "rnd", None):
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        torch.save(saved_dict, path)

        if getattr(self, "logger_type", None) in ["neptune", "wandb"] and not getattr(self, "disable_logs", False):
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        if getattr(self.alg, "rnd", None):
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        if load_optimizer and resumed_training:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            cenet_optimizer = getattr(self.alg, "cenet_optimizer", None)
            cenet_state = loaded_dict.get("cenet_optimizer_state_dict")
            if cenet_optimizer is not None and cenet_state is not None:
                cenet_optimizer.load_state_dict(cenet_state)
            if getattr(self.alg, "rnd", None):
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict.get("infos")
