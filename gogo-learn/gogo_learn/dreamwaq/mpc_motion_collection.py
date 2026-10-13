from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .mpc_amp_dataset import AMP_JOINT_ORDER, AMP_STATE_DIM, AMP_TRANSITION_DIM

# The 49D MPC JSON collection stores joint position/velocity blocks in the
# canonical A1 order: FL, FR, RL, RR, with hip/thigh/calf inside each block.
# Do not reuse the legacy LF/LH/RF/RH remap used by older motion formats.
SOURCE_JOINT_INDICES = np.arange(12, dtype=np.int64)
STYLE_NAMES = ('forward_slow', 'forward_medium', 'forward_fast', 'backward', 'lateral_left', 'lateral_right', 'turn_left', 'turn_right', 'mixed_left', 'mixed_right')

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def _finite(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f'{name} must have shape {shape}, got {array.shape}')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains non-finite values')
    return array

def _style_for_clip(name: str, command: np.ndarray) -> str:
    name = name.lower()
    if 'backward' in name:
        return 'backward'
    if 'turn_left' in name:
        return 'mixed_left' if abs(float(command[0])) > 0.1 else 'turn_left'
    if 'turn_right' in name:
        return 'mixed_right' if abs(float(command[0])) > 0.1 else 'turn_right'
    if name in {'left', 'lateral_left'}:
        return 'lateral_left'
    if name in {'right', 'lateral_right'}:
        return 'lateral_right'
    if 'left' in name and abs(float(command[1])) > 0.1:
        return 'mixed_left'
    if 'right' in name and abs(float(command[1])) > 0.1:
        return 'mixed_right'
    speed = abs(float(command[0]))
    return 'forward_slow' if speed <= 0.35 else ('forward_medium' if speed < 0.75 else 'forward_fast')

def _clip_command(value: Any) -> np.ndarray:
    command = np.asarray(value, dtype=np.float32)
    if command.shape != (3,) or not np.isfinite(command).all():
        raise ValueError(f'clip target must be a finite 3-vector, got {command.shape}')
    return command

def _load_clip_commands(source: Path) -> dict[str, np.ndarray]:
    manifest_path = source / 'collection_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'missing collection manifest: {manifest_path}')
    payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    commands = {str(item['name']): _clip_command(item['target']) for item in payload.get('clips', [])}
    if not commands:
        raise ValueError(f'collection manifest has no clips: {manifest_path}')
    return commands

def _load_49d_motion(path: Path) -> tuple[np.ndarray, float]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    frames = np.asarray(payload.get('Frames'), dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] != 49 or frames.shape[0] < 3:
        raise ValueError(f'{path} must contain at least 3 frames of 49D data, got {frames.shape}')
    if not np.isfinite(frames).all():
        raise ValueError(f'{path} contains non-finite motion values')
    frame_duration = float(payload.get('FrameDuration', 0.0))
    if not np.isfinite(frame_duration) or frame_duration <= 0.0:
        raise ValueError(f'{path} has invalid FrameDuration={frame_duration!r}')
    return frames, frame_duration

def _motion_arrays(frames: np.ndarray, frame_duration: float, command: np.ndarray) -> dict[str, np.ndarray]:
    count = frames.shape[0]
    root_pos = frames[:, 0:3].copy()
    root_pos[:, :2] -= root_pos[0, :2]
    root_quat = _finite('root_quat_xyzw', frames[:, 3:7], (count, 4))
    root_quat /= np.linalg.norm(root_quat, axis=1, keepdims=True).clip(min=1.0e-8)
    joint_pos = _finite('joint_pos', frames[:, 7:19][:, SOURCE_JOINT_INDICES], (count, 12))
    foot_pos = _finite('foot_pos_body', frames[:, 19:31].reshape(count, 4, 3), (count, 4, 3))
    base_lin_vel = _finite('base_lin_vel', frames[:, 31:34], (count, 3))
    base_ang_vel = _finite('base_ang_vel', frames[:, 34:37], (count, 3))
    joint_vel = _finite('joint_vel', frames[:, 37:49][:, SOURCE_JOINT_INDICES], (count, 12))
    root_height = _finite('root_height', frames[:, 2], (count,))
    foot_vel = np.gradient(foot_pos, frame_duration, axis=0, edge_order=1).astype(np.float32)
    foot_height_world = root_height[:, None] + foot_pos[:, :, 2]
    foot_contact = foot_height_world <= 0.045
    amp_state = np.concatenate((joint_pos, base_lin_vel, base_ang_vel, joint_vel, root_height[:, None]), axis=1).astype(np.float32)
    if amp_state.shape != (count, AMP_STATE_DIM):
        raise ValueError(f'generated AMP state has invalid shape: {amp_state.shape}')
    amp_transition = np.concatenate((amp_state[:-1], amp_state[1:]), axis=1)
    time_s = np.arange(count, dtype=np.float32) * float(frame_duration)
    return {'time_s': time_s, 'joint_pos': joint_pos, 'joint_vel': joint_vel, 'foot_pos_body': foot_pos, 'foot_vel_body': foot_vel, 'foot_contact': foot_contact, 'base_lin_vel': base_lin_vel, 'base_ang_vel': base_ang_vel, 'root_pos': root_pos, 'root_quat_xyzw': root_quat, 'root_height': root_height, 'base_height': root_height, 'command_b': np.repeat(command[None, :], count, axis=0), 'amp_state': amp_state, 'amp_transition': amp_transition}

def _save_motion(path: Path, arrays: dict[str, np.ndarray], *, name: str, style: str, source: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, schema=np.array('gogo_a1_pace_amp_motion/v3'), name=np.array(name), style=np.array(style), fps=np.array(fps, dtype=np.float32), joint_names=np.asarray(AMP_JOINT_ORDER), foot_names=np.asarray(('FL', 'FR', 'RL', 'RR')), **arrays)

def convert_collection(source: str | Path, output: str | Path) -> Path:
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f'Motion collection does not exist: {source}')
    commands = _load_clip_commands(source)
    styles = {name: [] for name in STYLE_NAMES}
    records = []
    excluded = []
    for input_path in sorted(source.glob('a1_mpc_*.txt')):
        clip_name = input_path.stem.removeprefix('a1_mpc_')
        command = commands.get(clip_name)
        if command is None:
            excluded.append({'source': str(input_path), 'reason': 'missing_clip_command'})
            continue
        try:
            frames, frame_duration = _load_49d_motion(input_path)
            arrays = _motion_arrays(frames, frame_duration, command)
        except ValueError as exc:
            excluded.append({'source': str(input_path), 'reason': str(exc)})
            continue
        style = _style_for_clip(clip_name, command)
        name = f'{input_path.stem}_000'
        output_path = output / f'{name}.npz'
        _save_motion(output_path, arrays, name=name, style=style, source=input_path, fps=1.0 / frame_duration)
        styles[style].append(output_path.name)
        records.append({'name': name, 'style': style, 'source': str(input_path), 'source_sha256': _sha256(input_path), 'output': output_path.name, 'output_sha256': _sha256(output_path), 'frames': int(arrays['amp_state'].shape[0]), 'duration_s': float(arrays['time_s'][-1]), 'command_b': command.tolist(), 'amp_state_dim': AMP_STATE_DIM, 'amp_transition_dim': AMP_TRANSITION_DIM})
    if not records:
        raise ValueError('motion collection produced no valid AMP clips')
    manifest = {'schema': 'gogo_a1_pace_amp/v3', 'fps': 50.0, 'amp_state_dim': AMP_STATE_DIM, 'amp_transition_dim': AMP_TRANSITION_DIM, 'amp_state_source': 'actual_robot_state', 'amp_state_contract': 'dof_pos+base_lin_vel+base_ang_vel+dof_vel+base_height', 'base_height_definition': 'root_z_minus_flat_ground_z', 'joint_order': list(AMP_JOINT_ORDER), 'source_joint_order': list(AMP_JOINT_ORDER), 'source_joint_indices': SOURCE_JOINT_INDICES.tolist(), 'foot_order': ['FL', 'FR', 'RL', 'RR'], 'styles': styles, 'required_styles': sorted(styles), 'motions': records, 'excluded': excluded, 'source_directory': str(source), 'source_collection_manifest': str(source / 'collection_manifest.json'), 'num_sequences': len(records)}
    manifest_path = output / 'manifest.json'
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest_path

__all__ = ['convert_collection']
