import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from gogo_learn.dreamwaq.mpc_motion_collection import convert_collection

class MpcMotionCollectionConverterTest(unittest.TestCase):
    def test_converts_new_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source'
            output = Path(directory) / 'out'
            source.mkdir()
            frames = np.zeros((4, 49), dtype=np.float64)
            frames[:, 2] = 0.314
            frames[:, 3:7] = (0.0, 0.0, 0.0, 1.0)
            frames[:, 7:19] = np.arange(12, dtype=np.float64)
            frames[:, 19:31] = -0.25
            frames[:, 31] = 0.8
            frames[:, 37:49] = np.arange(12, dtype=np.float64) + 100.0
            payload = {'FrameDuration': 0.02, 'Frames': frames.tolist()}
            (source / 'a1_mpc_forward.txt').write_text(json.dumps(payload), encoding='utf-8')
            collection = {'clips': [{'name': 'forward', 'target': [0.8, 0.0, 0.0]}]}
            (source / 'collection_manifest.json').write_text(json.dumps(collection), encoding='utf-8')

            manifest_path = convert_collection(source, output)
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['schema'], 'gogo_a1_pace_amp/v3')
            self.assertEqual(manifest['amp_state_dim'], 31)
            self.assertEqual(manifest['styles']['forward_fast'], ['a1_mpc_forward_000.npz'])

            with np.load(output / 'a1_mpc_forward_000.npz') as motion:
                self.assertEqual(motion['amp_state'].shape, (4, 31))
                self.assertEqual(motion['amp_transition'].shape, (3, 62))
                self.assertTrue(np.allclose(motion['base_height'], 0.314))
                self.assertTrue(np.allclose(motion['command_b'], [0.8, 0.0, 0.0]))
                expected = list(range(12))
                self.assertTrue(np.allclose(motion['joint_pos'][0], expected))
