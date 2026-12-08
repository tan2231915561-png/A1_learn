"""Generate the gogo2 foot-frame adapter with the simulator's bundled OpenUSD."""
from pathlib import Path
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.find_spec('isaacsim')
usd = next((Path(spec.origin).parent / 'extscache').glob('omni.usd.libs-*'))
sys.path.insert(0, str(usd))
handles = [os.add_dll_directory(str(p)) for p in (usd / 'bin', usd / 'lib') if p.is_dir()]
from gogo_learn.gogo2.asset_contract import prepare_asset

if __name__ == '__main__':
    directory = ROOT / 'assets/gogo2'
    report = prepare_asset(directory / 'inspection_modified_final.usd', directory / 'gogo2.usda')
    report['runtime_actuation'] = {
        'max_torque_kgf_cm': 7.5, 'max_torque_nm': 7.5 * 9.80665 * 0.01,
        'gain_status': 'undetermined by user; simulation preview defaults only',
        'preview_kp': 5.0, 'preview_kd': 0.1,
    }
    (directory / 'model_contract.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
