"""Read terrain-training progress and recommend bounded, recorded interventions.

No simulator is created and no training process is changed by this module.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

FAMILIES = ('pyramid_stairs', 'pyramid_stairs_inv', 'boxes', 'random_rough', 'hf_pyramid_slope', 'hf_pyramid_slope_inv')


def remaining_budget(budget, accepted, start, saved):
    if saved < start or accepted < 0 or budget < accepted:
        raise ValueError('Invalid saved iteration or accepted budget')
    return max(0, budget - accepted - (saved - start + 1))


def assess_windows(windows):
    required = ('complex', 'failure', 'top_stairs', 'top_stairs_inv', *FAMILIES)
    if len(windows) != 3 or any(k not in w or not math.isfinite(w[k]) for w in windows for k in required):
        return dict(decision='insufficient', reason='Need three complete finite windows')
    first, middle, last = windows
    gains = {k: last[k] - first[k] for k in ('complex', *FAMILIES)}
    if last['failure'] > first['failure'] + .05:
        return dict(decision='attention', reason='Base-contact termination increased by more than 5 percentage points', gains=gains)
    if max(last['top_stairs'], last['top_stairs_inv']) >= .20:
        return dict(decision='continue', reason='High stair levels may recycle; do not infer plateau from their mean', gains=gains)
    tracked = ('complex', 'pyramid_stairs', 'pyramid_stairs_inv')
    growing = any(max(gains[k], last[k] - middle[k], middle[k] - first[k]) >= .15 for k in tracked)
    stalled_families = sum(max(gains[k], last[k] - middle[k], middle[k] - first[k]) < .15 for k in FAMILIES)
    if growing or stalled_families < 4:
        return dict(decision='continue', reason='Complex terrain or a stair family is still improving', gains=gains)
    return dict(decision='plateau_candidate', reason='Three 500-update windows show no material terrain/stair gain', gains=gains)


def confirm_plateau(previous, *, step, now):
    return bool(previous and previous.get('decision') == 'plateau_candidate'
                and step - previous['step'] >= 200 and now - previous['time'] >= 1500)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _inspect_experiment(root):
    import psutil
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    root = Path(root).resolve()
    state = json.loads((root / 'experiment.json').read_text(encoding='utf-8-sig'))
    if not state['segments']:
        return dict(decision='ready', reason='No segment launched')
    segment = state['segments'][-1]
    launch = segment['launch']
    runs = list((Path(state['repo']) / 'logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0').glob('*_' + launch['RunName']))
    result = dict(decision='insufficient', time=time.time(), segment=segment['index'], boost_stage=state['boost_stage'])
    processes = []
    for process in psutil.process_iter(['pid', 'cmdline']):
        args = process.info['cmdline'] or []
        if launch['RunName'] in args and any(Path(a).name == 'isaaclab_train.py' for a in args):
            processes.append(process.info['pid'])
    result['training_pids'] = processes
    logs = ''.join(Path(launch[k]).read_text(encoding='utf-8', errors='replace')[-2_000_000:]
                   for k in ('Stdout', 'Stderr') if Path(launch[k]).exists())
    if any(bad in logs for bad in ('Traceback (most recent call last)', 'RuntimeError:', 'FloatingPointError:')):
        return dict(result, decision='failed', reason='Training log contains a fatal error')
    if len(runs) != 1:
        return dict(result, decision='insufficient' if processes and len(runs) == 0 else 'failed',
                    reason='Waiting for run creation' if processes and len(runs) == 0 else 'Missing or ambiguous run after trainer exit')
    run = runs[0]
    result['run_directory'] = str(run)
    events = EventAccumulator(str(run), size_guidance={'scalars': 0}).Reload()
    tags = events.Tags()['scalars']
    if 'Perf/collection time' not in tags:
        return dict(result, decision='insufficient' if processes else 'failed',
                    reason='Waiting for first training scalar' if processes else 'Trainer exited before writing iteration scalars')
    points = events.Scalars('Perf/collection time')
    last = points[-1]
    result.update(step=last.step, segment_updates=last.step-segment['start_iteration']+1,
                  completed_updates=state['accepted_updates']+last.step-segment['start_iteration']+1,
                  remaining_updates=max(0, state['budget_iterations']-state['accepted_updates']-last.step+segment['start_iteration']-1),
                  event_age_seconds=result['time']-last.wall_time)
    checkpoints = sorted((p for p in run.glob('model_*.pt') if re.fullmatch(r'model_\d+\.pt', p.name)), key=lambda p: int(p.stem.split('_')[-1]))
    if checkpoints:
        saved = checkpoints[-1]
        saved_iteration = int(saved.stem.split('_')[-1])
        result.update(resume_checkpoint=str(saved), saved_iteration=saved_iteration,
                      remaining_from_saved=remaining_budget(state['budget_iterations'], state['accepted_updates'], segment['start_iteration'], saved_iteration))
    if any(not math.isfinite(events.Scalars(tag)[-1].value) for tag in tags if events.Scalars(tag)):
        result.update(decision='failed', reason='A training scalar is nonfinite')
    elif not processes:
        final = run / f"model_{segment['expected_final']}.pt"
        if last.step == segment['expected_final'] and final.is_file():
            import torch
            checkpoint = torch.load(final, map_location='cpu', weights_only=False)
            finite = all(torch.isfinite(v).all() for key in ('model_state_dict', 'amp_discriminator_state_dict')
                         for v in checkpoint[key].values())
            if int(checkpoint['iter']) == segment['expected_final'] and checkpoint['amp_enabled'] and finite:
                result.update(decision='complete', reason='Expected final iteration and finite checkpoint confirmed')
            else:
                result.update(decision='failed', reason='Final checkpoint failed validation')
        else:
            result.update(decision='failed', reason='Training exited without expected final iteration/checkpoint')
    elif result['event_age_seconds'] > 180:
        result.update(decision='attention', reason='Scalar events have stopped advancing for more than 180 seconds')
    elif result['segment_updates'] < 1500:
        result['reason'] = 'Observe at least 1500 updates before considering a reward change'
    else:
        mapping = {'complex': 'Curriculum/terrain_levels', 'failure': 'Episode_Termination/base_contact'}
        mapping.update({name: 'Curriculum/terrain_type_metrics/' + name + '/mean_level' for name in FAMILIES})
        windows = []
        try:
            for offset in (2, 1, 0):
                high = last.step - offset * 500
                low = high - 499
                window = {}
                for name, tag in mapping.items():
                    values = [p.value for p in events.Scalars(tag) if low <= p.step <= high]
                    if len(values) < 490 or not all(math.isfinite(v) for v in values):
                        raise ValueError('Incomplete or nonfinite window: ' + tag)
                    window[name] = sum(values) / len(values)
                for key, family in [('top_stairs', 'pyramid_stairs'), ('top_stairs_inv', 'pyramid_stairs_inv')]:
                    fractions = []
                    for level in (8, 9):
                        values = [p.value for p in events.Scalars(f'Curriculum/terrain_type_metrics/{family}/level_{level}_fraction') if low <= p.step <= high]
                        if len(values) < 490 or not all(math.isfinite(v) for v in values):
                            raise ValueError('Incomplete stair top-level fraction')
                        fractions.append(sum(values) / len(values))
                    window[key] = sum(fractions)
                windows.append(window)
            result.update(assess_windows(windows), windows=windows)
        except (KeyError, ValueError) as exc:
            result.update(decision='insufficient', reason=str(exc))
    return result


def inspect_experiment(root, record=False):
    root = Path(root).resolve()
    try:
        result = _inspect_experiment(root)
    except Exception as exc:
        result = dict(decision='attention', time=time.time(), reason=f'Monitor could not verify training: {type(exc).__name__}: {exc}')
    monitor_path = root / 'monitor_state.json'
    previous_state = json.loads(monitor_path.read_text(encoding='utf-8-sig')) if monitor_path.exists() else {}
    previous = previous_state.get('plateau_anchor') if previous_state.get('segment') == result.get('segment') else None
    anchor = None
    if result['decision'] == 'plateau_candidate':
        anchor = previous or dict(step=result['step'], time=result['time'], decision='plateau_candidate')
        if confirm_plateau(previous, step=result['step'], now=result['time']):
            result.update(decision='boost' if result['boost_stage'] < 2 else 'continue', reason='Confirmed prolonged plateau' if result['boost_stage'] < 2 else 'Two allowed reward trials already used; continue without further changes')
        result['plateau_anchor'] = anchor
    if record:
        _write_json(root / 'monitor_report.json', result)
        _write_json(monitor_path, dict(segment=result.get('segment'), plateau_anchor=anchor, last_check=result))
        with (root / 'monitor_history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(result, allow_nan=False) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    print(json.dumps(inspect_experiment(args.experiment, record=args.record), indent=2, allow_nan=False))


if __name__ == '__main__': main()
