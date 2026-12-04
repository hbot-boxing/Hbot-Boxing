import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

from holoboxing.training.envs.mujoco_env import MujocoSandbagEnv
from holoboxing.training.envs.mujoco_physics import CompetitionPhysics
from holoboxing.training.rsl_rl.runners.on_policy_runner import OnPolicyRunner, normalize_observations
from holoboxing.training.tasks.combat.mdp import rewards

OUT = Path(os.environ['FIXED_RETURN_OUT'])
OUT.mkdir(parents=True, exist_ok=True)
MODE = os.environ.get('FIXED_RETURN_MODE', 'baseline')
STEPS = int(os.environ.get('FIXED_RETURN_STEPS', '1500'))
rows = []
frames = []
current = {'step': 0, 'agent': 'robot_A'}


def capture(values):
    state = values['state']
    for env, hand in (values['release'] | values['event']).nonzero().tolist():
        row = dict(step=current['step'], agent=current['agent'], env=env, hand=hand)
        for key in ('phase', 'hit', 'quality', 'path', 'peak', 'age', 'return_age', 'return_path', 'return_distance', 'return_best', 'return_raw', 'payment', 'anchor', 'return_origin', 'previous'):
            row[key] = state[key][env, hand].detach().cpu().tolist()
        for key in ('accept', 'done', 'cancel', 'collision', 'expired', 'event', 'efficiency', 'chord', 'forward', 'guard_distance', 'inside', 'local', 'hits', 'torso_hits'):
            row[key] = values[key][env, hand].detach().cpu().tolist()
        rows.append(row)


source = Path(rewards.__file__)
node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'short_straight_cycle')
index = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == 'phase' and isinstance(t.slice, ast.Name) and t.slice.id == 'release' for t in n.targets))
node.body.insert(index, ast.parse('capture(locals())').body[0])
namespace = dict(rewards.__dict__, capture=capture)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(source), 'exec'), namespace)
rewards.short_straight_cycle = namespace['short_straight_cycle']
from holoboxing.training.envs import mujoco_rewards
original_short = mujoco_rewards.short_straight_reward


def short(env, asset_cfg, component):
    current.update(step=env.common_step_counter, agent=asset_cfg.name)
    return original_short(env, asset_cfg, component)


mujoco_rewards.short_straight_reward = short
original_physics_reset = CompetitionPhysics.reset


def physics_reset(self, ids):
    original_physics_reset(self, ids)
    qpos = wp.to_torch(self.data.qpos)
    for qi in self.root_qis:
        sign = 1 if float(self.initial.qpos[qi]) > 0 else -1
        qpos[ids, qi] = sign * .325
    self.targets[ids] = qpos[ids][:, self.qi]


CompetitionPhysics.reset = physics_reset
original_reset = MujocoSandbagEnv._reset


def reset(self, ids):
    uniform = self.uniform
    self.uniform = lambda shape, lo, hi: torch.zeros(shape, device=self.device)
    try:
        original_reset(self, ids)
    finally:
        self.uniform = uniform
    self.next_push[ids] = float('inf')


MujocoSandbagEnv._reset = reset
original_learn = OnPolicyRunner.learn


@torch.no_grad()
def frozen(self):
    self.policy.eval()
    observations = self.env.reset()
    env = self.env
    start_position = env.scene['robot_B'].data.root_pos_w.clone()
    reference_position = None
    sums = {}
    for step in range(STEPS):
        snap = normalize_observations(self.normalizers, observations, update=False)
        action = self.policy.actor_mean('ego', snap['robot_A'][0])
        if hasattr(self.policy, 'execute'):
            action = self.policy.execute('ego', action)
        observations, task, done, info = env.step({'robot_A': action, 'robot_B': torch.zeros(env.num_envs, 225, device=self.device)})
        standing = env.standing_reference
        if reference_position is None:
            reference_position = standing.position.clone()
        a, b = [env.scene[k].data for k in ('robot_A', 'robot_B')]
        contact = env.physics.legal_touch_history[:, :4, 0].any((1, 2))
        frames.append(dict(step=step, root_distance=(a.root_pos_w[:, :2]-b.root_pos_w[:, :2]).norm(dim=-1).cpu().tolist(), target_drift=(standing.position-reference_position).norm(dim=-1).amax((1, 2)).cpu().tolist(), target_actual_drift=(b.root_pos_w-start_position).norm(dim=-1).cpu().tolist(), b_height=b.root_pos_w[:, 2].cpu().tolist(), contact=contact.cpu().tolist(), done=done.cpu().tolist(), invalid=info.get('invalid_envs', torch.zeros_like(done)).cpu().tolist()))
        for key, value in env.reward_terms.items():
            if isinstance(value, dict):
                for name, tensor in value.items():
                    sums[key+'/'+name] = sums.get(key+'/'+name, 0.) + float(tensor.sum())
        if step % 100 == 0:
            print('FROZEN_STEP', step, 'events', len(rows), flush=True)
    own = [r for r in rows if r['agent'] == 'robot_A']
    accepted = [r for r in own if r['accept']]
    recovered = [r for r in own if r['done'] and not r['cancel'] and r['hit'] > 0]
    distances = np.asarray([f['root_distance'] for f in frames])
    drift = np.asarray([f['target_actual_drift'] for f in frames])
    contact_fraction = np.asarray([f['contact'] for f in frames]).mean(axis=0)
    invalid = sum(sum(f['invalid']) for f in frames)
    fallen_target = any(min(f['b_height']) < .30 for f in frames)
    overlap = bool((distances < .35).any())
    unstable = fallen_target or overlap or float(contact_fraction.max()) > .5 or float(drift.max()) > .30
    result = dict(status='FAIL' if unstable or invalid else ('PASS' if recovered else 'BLOCKED'), mode=MODE, steps=STEPS, num_envs=env.num_envs, accepted=len(accepted), recovered=len(recovered), target_fallen=fallen_target, overlap=overlap, invalid=invalid, root_distance_quantiles=np.quantile(distances, [0, .1, .5, .9, 1]).tolist(), target_actual_drift_max=float(drift.max()), contact_fraction_max=float(contact_fraction.max()), reward_sums=sums, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), initialization='policy-checkpoint actor and actor statistics; new optimizer/value/AMP; frozen deterministic actor', reason='target instability/contact or nonfinite' if unstable or invalid else ('native accepted-hit return coverage' if recovered else 'no legal accepted-hit recovery sample; training not started'))
    (OUT/'events.json').write_text(json.dumps(rows, allow_nan=False))
    (OUT/'frames.json').write_text(json.dumps(frames, allow_nan=False))
    (OUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2), flush=True)
    return result


def learn(self, *args, **kwargs):
    if MODE != 'train':
        frozen(self)
        return MODE
    return original_learn(self, *args, **kwargs)


OnPolicyRunner.learn = learn
from holoboxing.training.train_rl import main
main(sys.argv[1:])
