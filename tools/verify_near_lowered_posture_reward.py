import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.envs import mujoco_rewards
from holoboxing.training.tasks.combat.mdp.rewards import near_lowered_posture_reward

spec = importlib.util.spec_from_file_location('head_probe', Path(__file__).with_name('probe_near_lowered_posture_reward.py'))
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
base = probe.OUT
summary = json.loads((base / 'mechanism.json').read_text())
assert summary['status'] == 'PASS'
samples = np.load(base / 'samples.npz')
checks = []


def production(pos, quat, opponent, role, yaw=0., floor_shift=0., dtype=torch.float64):
    pos, quat, opponent = pos.copy(), quat.copy(), opponent.copy()
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    pos = pos @ rot.T + [3.4, -2.1, floor_shift]
    opponent = opponent @ rot.T + [3.4, -2.1, floor_shift]
    for row in quat:
        for q in row:
            old = q.copy()
            mujoco.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]), old)
    own = SimpleNamespace(body_names=['pelvis', 'torso_link'], data=SimpleNamespace(
        body_pos_w=torch.tensor(pos, dtype=dtype), body_quat_w=torch.tensor(quat, dtype=dtype),
        root_pos_w=torch.tensor(pos[:, 0], dtype=dtype), root_quat_w=torch.tensor(quat[:, 0], dtype=dtype)))
    other = SimpleNamespace(body_names=['torso_link'], data=SimpleNamespace(body_pos_w=torch.tensor(opponent[:, None], dtype=dtype)))
    initial = SimpleNamespace(xmat=probe.initial.xmat.copy(), xpos=probe.initial.xpos.copy(), geom_xpos=probe.initial.geom_xpos.copy())
    initial.xpos[:, 2] += floor_shift
    initial.geom_xpos[:, 2] += floor_shift
    env = SimpleNamespace(scene={role: own}, get_opponent=lambda name: other,
        physics=SimpleNamespace(host=probe.m, initial=initial, floor_height=probe.floor + floor_shift))
    raw = near_lowered_posture_reward(env, SceneEntityCfg(role))
    repeated = near_lowered_posture_reward(env, SceneEntityCfg(role))
    assert torch.allclose(raw, repeated, atol=0, rtol=0)
    return raw.numpy()


for name in samples.files:
    if not name.endswith('_features'):
        continue
    key = name[:-9]
    a, pos, quat, opp = [samples[key + suffix] for suffix in ('_features', '_pos', '_quat', '_opponent')]
    expected = probe.reward(a)
    for role in ('robot_A', 'robot_B'):
        for yaw, shift in ((0., 0.), (.7, 0.), (2.8, .63)):
            raw = production(pos, quat, opp, role, yaw, shift)
            error = float(np.max(np.abs(raw - expected)))
            assert np.allclose(raw, expected, atol=1e-8, rtol=1e-7), (key, role, yaw, error)
            checks.append(dict(source=key, role=role, yaw=yaw, floor_shift=shift, samples=len(a), max_abs_error=error))
    raw32 = production(pos, quat, opp, 'robot_B', .7, dtype=torch.float32)
    assert np.allclose(raw32, expected, atol=3e-6, rtol=3e-5)
    checks.append(dict(source=key, role='robot_B', dtype='float32', samples=len(a), max_abs_error=float(np.max(np.abs(raw32 - expected)))))
    if key == 'uploaded800_blue':
        p, q, o = pos[100:101], quat[100:101], opp[100:101]
        dangerous = p.copy()
        for part in (0, 1):
            dangerous[:] = p
            dangerous[:, part, 2] = probe.floor + .299
            assert production(dangerous, q, o, 'robot_A')[0] == 0
        far = o.copy()
        far[:, :2] = p[:, 1, :2] + [1., 0.]
        assert production(p, q, far, 'robot_A')[0] == 0
        for bad in (np.nan, np.inf, -np.inf):
            invalid = p.copy()
            invalid[:, 1, 2] = bad
            assert production(invalid, q, o, 'robot_A')[0] == 0
        lowered = p.copy()
        lowered[:, :, 2] -= .01
        assert production(lowered, q, o, 'robot_A')[0] > production(p, q, o, 'robot_A')[0]
        reset = np.concatenate((p, lowered, p))
        reset_raw = production(reset, np.repeat(q, 3, axis=0), np.repeat(o, 3, axis=0), 'robot_A')
        assert reset_raw[0] == reset_raw[2]

for role in ('robot_A', 'robot_B'):
    terms = [item for item in mujoco_rewards.terms(role) if item[0] == 'near_lowered_posture_reward']
    assert len(terms) == 1 and terms[0][1] == 0.0 and terms[0][2] is near_lowered_posture_reward
for name, weight in [('rewards_a_guard_return_08.json', .01), ('rewards_a_guard_return_08_stage1.json', .02)]:
    config = json.loads((Path('/home/yjh/H-Bot/configs') / name).read_text())
    assert config['near_lowered_posture_reward'] == weight

posture_checks = {}
q = probe.initial.qpos.copy()
joint = probe.m.joint('p1_waist_pitch_joint').qposadr[0]
origin = q[joint]
for angle in (-20., 0., 10., 20., 30., 45., 60., 80., 90.):
    q[joint] = origin + np.deg2rad(angle)
    a, p, quat, opp = probe.features(q, 'red')
    a[5] = .55
    opp[:2] = p[1, :2] + [.55, 0.]
    actual = production(p[None], quat[None], opp[None], 'robot_A')[0]
    assert np.isclose(actual, probe.reward(a[None])[0], atol=1e-10)
    posture_checks[str(angle)] = dict(head_height=float(a[0]), raw=float(actual))
assert posture_checks['30.0']['raw'] > posture_checks['20.0']['raw'] > posture_checks['10.0']['raw']
assert posture_checks['90.0']['raw'] == 0 and posture_checks['80.0']['raw'] == 0
for angle in (45., 90., 180.):
    q = probe.initial.qpos.copy()
    joint = probe.m.joint('p1_waist_roll_joint').qposadr[0]
    q[joint] += np.deg2rad(angle)
    a, p, quat, opp = probe.features(q, 'red')
    opp[:2] = p[1, :2] + [.55, 0.]
    assert production(p[None], quat[None], opp[None], 'robot_B')[0] == 0
fk_report = json.loads((base / 'fk_support.json').read_text())
fk_direction = []
for bend in (.65, .70, .75):
    rows = [r for r in fk_report['poses'] if r['bend'] == bend and r['joint_limits']
            and r['support_projection_margin_m'] > 0 and r['glove_ground_clearance_m'] > .30]
    payments = []
    heights = []
    for row in rows:
        a, pos, quat, opp = probe.features(np.array(row['qpos']), 'red')
        opp[:2] = pos[1, :2] + [.55, 0.]
        payments.append(float(production(pos[None], quat[None], opp[None], 'robot_A')[0]))
        heights.append(float(a[0]))
    if len(rows) >= 2:
        assert np.all(np.diff(heights) < 0) and np.all(np.diff(payments) >= -1e-12)
        fk_direction.append(dict(bend=bend, head_heights=heights, payments=payments))
assert fk_direction and any(r['payments'][-1] > r['payments'][0] for r in fk_direction)
evidence = json.loads(Path('/mnt/hbotdata/tmp/replay_lowered_w3r_evidence_20261202.json').read_text())
real_direction = []
for row in sorted([r for r in evidence['rows'] if r['accepted'] and 45 <= r['time'] < 50], key=lambda r: -r['head_height']):
    a, pos, quat, opp = probe.features(np.array(row['qpos']), 'blue')
    opp[:2] = pos[1, :2] + [.55, 0.]
    raw = float(production(pos[None], quat[None], opp[None], 'robot_B')[0])
    expected = a.copy()
    expected[5] = .55
    assert np.isclose(raw, probe.reward(expected[None])[0], atol=1e-10)
    real_direction.append(dict(time=row['time'], head_height=float(a[0]), payment=raw))
assert len(real_direction) > 1 and np.all(np.diff([r['payment'] for r in real_direction]) >= -1e-12)
assert real_direction[-1]['payment'] == 1. and real_direction[0]['payment'] < 1.
assert all(bool(v) for v in summary['checks'].values())
source = Path('/mnt/hbotdata/tmp/HoloMotion/holoboxing/training/tasks/combat/mdp/rewards.py')
tree = ast.parse(source.read_text())
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'near_lowered_posture_reward')
text = ast.get_source_segment(source.read_text(), function)
assert '.696668' not in text and '18.806' not in text and 'pitch =' not in text
result = dict(status='PASS', actual_waist_pitch_checks=posture_checks, production_checks=checks, max_abs_error=max(c['max_abs_error'] for c in checks),
    real_replay_controlled_gate_direction=real_direction, direction_limitation='Real poses with distance controlled to .55 and safety eligibility fixed; ordering verifies scoring, not causal behavior.', actual_supported_fk_direction=fk_direction, samples_per_source={name[:-9]:len(samples[name]) for name in samples.files if name.endswith('_features')}, boundary_checks='危险骨盆/躯干、非有限、near/far、降头方向、重复调用、reset后相同输入、旧靶点消失；机制检查见mechanism.json',
    weights_unchanged=True, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    limitation='CPU float64真实FK全帧及世界旋转/地面平移等价；未运行GPU训练、物理新对局或行为验收。')
(base / 'production_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
