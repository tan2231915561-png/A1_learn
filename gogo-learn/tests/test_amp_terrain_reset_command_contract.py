import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
AMP_CFG = REPO_ROOT / "isaaclab_ext" / "a1_locomotion" / "pace_dreamwaq_amp_env_cfg.py"
AMP_ENVS = REPO_ROOT / "isaaclab_ext" / "a1_locomotion" / "envs.py"


def _class_source(source: str, class_name: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return ast.get_source_segment(source, node) or ""
    raise AssertionError(f"missing class {class_name}")


class AmpTerrainResetCommandContractTest(unittest.TestCase):
    def test_amp_terrain_curriculum_matches_go2_command_resampling_window(self) -> None:
        source = AMP_CFG.read_text(encoding="utf-8")
        class_source = _class_source(source, "GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg")
        self.assertIn("resampling_time_range = (5.0, 10.0)", class_source)

    def test_expert_reset_selection_is_flat_terrain_only(self) -> None:
        source = AMP_ENVS.read_text(encoding="utf-8")
        self.assertIn("flat_env_ids = env_ids[amp_flat_terrain_mask(self)[env_ids]]", source)
        self.assertIn("self._amp_nonflat_reset_count", source)

    def test_amp_terrain_curriculum_disables_expert_state_initialization(self) -> None:
        source = AMP_CFG.read_text(encoding="utf-8")
        class_source = _class_source(source, "GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg")
        self.assertIn("self.amp_expert_state_initialization = False", class_source)

    def test_terrain_initial_level_can_be_limited_for_clean_curriculum_restart(self) -> None:
        source = AMP_CFG.read_text(encoding="utf-8")
        class_source = _class_source(source, "GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg")
        self.assertIn("GOGO_TERRAIN_MAX_INIT_LEVEL", class_source)
        self.assertIn("max_init_level", class_source)
        self.assertIn("self.scene.terrain.max_init_terrain_level = max_init_level", class_source)

    def test_terrain_go2_adaptive_profile_uses_relaxed_contact_contract(self) -> None:
        source = AMP_CFG.read_text(encoding="utf-8")
        class_source = _class_source(source, "GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg")
        self.assertIn("terrain_go2_adaptive_24000", class_source)
        self.assertIn("enabled_self_collisions = True", class_source)
        self.assertIn('"history_length": 1', class_source)
        self.assertIn('body_names=(".*_thigh",)', class_source)


if __name__ == "__main__":
    unittest.main()
