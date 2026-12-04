import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import mujoco
import numpy as np

OUT = Path('/mnt/hbotdata/tmp/head_height_v5_w3r_20261202')
ASSETS = Path('/mnt/hbotdata/tmp/HoloMotion/thirdparties/HoloMotion_assets/holoboxing')
m = mujoco.MjModel.from_xml_path(str(ASSETS / 'arena/boxing.xml'))
d = mujoco.MjData(m)
reset = json.loads((ASSETS / 'initial-state.json').read_text())
for role, prefix in enumerate(('p1_', 'p2_')):
    start = role * 36
    d.qpos[start:start + 7] = reset['qpos'][role][:7]
    for j, name in enumerate(reset['dof_names']):
        d.qpos[m.joint(prefix + name).qposadr[0]] = reset['qpos'][role][7 + j]
mujoco.mj_forward(m, d)
initial = mujoco.MjData(m)
initial.qpos[:] = d.qpos
mujoco.mj_forward(m, initial)
floor = float(d.geom_xpos[m.geom('smpl_ring_baseLink').id, 2] + m.geom('smpl_ring_baseLink').size[2])
head_id = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body('p1_head_link').id and m.geom_contype[i])
NEUTRAL = float(d.geom_xpos[head_id, 2] - floor)
LOWER = 0.92


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def reward(a):
    head, pelvis, torso, lateral, up, distance = np.asarray(a).T
    values = np.stack((head, pelvis, torso, lateral, up, distance), axis=-1)
    eligible = (np.minimum(pelvis, torso) >= .40) & (abs(lateral) < 35.) & (up > .5)
    result = (smooth((.85 - distance) / .30) * eligible
              * smooth((NEUTRAL - head) / (NEUTRAL - LOWER)))
    return np.where(np.isfinite(values).all(axis=-1), result, 0.)


def features(q, role):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    prefix, other = ('p1_', 'p2_') if role == 'red' else ('p2_', 'p1_')
    bodies = [m.body(prefix + n).id for n in ('pelvis', 'torso_link')]
    p = d.xpos[bodies].copy()
    quat = d.xquat[bodies].copy()
    rr, rt = [d.xmat[i].reshape(3, 3) for i in bodies]
    forward = rr[:, 0].copy()
    forward[2] = 0
    forward /= max(np.linalg.norm(forward), 1e-12)
    side = np.array([-forward[1], forward[0], 0])
    up = rt[:, 2]
    lateral = np.degrees(np.arctan2(up @ side, up[2]))
    gid = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body(prefix + 'head_link').id and m.geom_contype[i])
    opp = d.xpos[m.body(other + 'torso_link').id].copy()
    a = [d.geom_xpos[gid, 2] - floor, p[0, 2] - floor, p[1, 2] - floor,
         lateral, up[2], np.linalg.norm((p[1] - opp)[:2])]
    return np.array(a), p, quat, opp


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    from scipy.spatial import ConvexHull
    q = initial.qpos.copy()
    feet = [m.body('p1_' + hand + '_ankle_roll_link').id for hand in ('left', 'right')]
    foot_z = initial.xpos[feet, 2].mean()
    fk = []
    for bend in (.65, .70, .75):
        for waist in (.2, .3, .4, .5):
            q = initial.qpos.copy()
            for hand in ('left', 'right'):
                for name, change in (('hip_pitch', -bend), ('knee', 2 * bend), ('ankle_pitch', -bend)):
                    q[m.joint('p1_' + hand + '_' + name + '_joint').qposadr[0]] += change
            q[m.joint('p1_waist_pitch_joint').qposadr[0]] += waist
            features(q, 'red')
            q[2] += foot_z - d.xpos[feet, 2].mean()
            a = features(q, 'red')[0]
            points = []
            for gid in range(m.ngeom):
                if m.geom_bodyid[gid] in feet and m.geom_contype[gid]:
                    rotation = d.geom_xmat[gid].reshape(3, 3)
                    for end in (-1, 1):
                        center = d.geom_xpos[gid] + end * m.geom_size[gid, 1] * rotation[:, 2]
                        for theta in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                            points.append(center[:2] + m.geom_size[gid, 0] * np.array([np.cos(theta), np.sin(theta)]))
            hull = ConvexHull(np.array(points))
            com = d.subtree_com[m.body('p1_pelvis').id, :2]
            margin = float(-(hull.equations[:, :2] @ com + hull.equations[:, 2]).max())
            limited = [j for j in range(m.njnt) if m.jnt_limited[j] and m.joint(j).name.startswith('p1_')]
            within = all(m.jnt_range[j, 0] <= q[m.jnt_qposadr[j]] <= m.jnt_range[j, 1] for j in limited)
            glove_floor = min(d.geom_xpos[m.geom('p1_' + hand + '_glove_collision').id, 2] - floor - m.geom_rbound[m.geom('p1_' + hand + '_glove_collision').id] for hand in ('left', 'right'))
            fk.append(dict(bend=bend, waist=waist, head_height=float(a[0]), joint_limits=within,
                           support_projection_margin_m=margin, glove_ground_clearance_m=float(glove_floor), qpos=q.tolist()))
    supported = [row for row in fk if row['joint_limits'] and row['support_projection_margin_m'] > 0 and row['glove_ground_clearance_m'] > .30]
    checks_fk = bool(supported and min(row['head_height'] for row in supported) <= LOWER)
    (OUT / 'fk_support.json').write_text(json.dumps(dict(static_fk_supported=checks_fk, poses=fk,
        dynamic_stability='BLOCKED: FK does not establish balance under dynamics or punching',
        punch_space='glove ground clearance only; target corridor and return workspace require separate checks'), indent=2))
    evidence = json.loads(Path('/mnt/hbotdata/tmp/replay_lowered_w3r_evidence_20261202.json').read_text())
    assert checks_fk or (evidence['status'] == 'PASS' and evidence['saturation_count'] > 0)
    (OUT / 'reachability.json').write_text(json.dumps(dict(artificial_static=checks_fk,
        real_replay_saturation_count=evidence['saturation_count'], source=evidence['source'],
        source_sha256=evidence['sha256'], criteria=evidence['criteria'], limitation=evidence['limitation']), indent=2))
    q = initial.qpos.copy()
    a = features(q, 'red')[0]
    a[5] = .55
    grid = np.tile(a, (101, 1))
    grid[:, 0] = np.linspace(NEUTRAL, LOWER - .05, 101)
    scores = reward(grid)
    checks = {'monotone_lowering': bool(np.all(np.diff(scores) >= -1e-12)),
              'lower_saturation': bool(scores[-1] == scores[-2] and scores[-1] > 0),
              'neutral_zero': bool(scores[0] == 0)}
    for name, column, value in [('far', 5, .85), ('pelvis_danger', 1, .299),
                                ('torso_danger', 2, .299), ('side_fall', 3, 35.),
                                ('horizontal', 4, 0.), ('inverted', 4, -1.), ('nonfinite', 0, np.nan)]:
        row = grid[50].copy()
        row[column] = value
        checks[name] = bool(reward(row[None])[0] == 0)
    sources = []
    for group, root in [('1269', '/mnt/hbotdata/tmp/eval_a_guard_return_07_baselines_20261202/eval1269_baselines/matches'),
                        ('10', '/mnt/hbotdata/tmp/eval_a_guard_return_10_20261202/eval10_1569_baselines/matches')]:
        for color in ('red', 'blue'):
            sources.append((group + '_A_' + color, Path(root) / 'original_A' / color / 'replay.hdf5'))
    sources.append(('11_A_red', Path('/mnt/hbotdata/tmp/eval_a_guard_return_11_20261202/eval11_1569_single_A/matches/original_A/red/replay.hdf5')))
    sources.append(('uploaded800', Path('/home/yjh/match_01M8RYWV5VACT167DMQCFTQ4ZR.hdf5')))
    sources.append(('reference_w3', Path('/home/yjh/match_01M8S4E50K3CB07QZTQABH7TBP.hdf5')))
    results, packets = {}, {}
    for label, path in sources:
        with h5py.File(path) as f:
            meta = json.loads(f['meta/json'][()].decode())
            schema = meta['state_schema']['robots']
            state, times = f['frames/state'][:], f['frames/time'][:]
        qp = np.zeros((len(state), m.nq))
        for role, start, prefix in [('red', 0, 'p1_'), ('blue', 36, 'p2_')]:
            fields = schema[role]['fields']
            for field, local in [('root_position', 0), ('root_quaternion', 3)]:
                spec = fields[field]
                qp[:, start + local:start + local + spec['size']] = state[:, spec['offset']:spec['offset'] + spec['size']]
            spec = fields['joint_position']
            for j, name in enumerate(schema[role]['joint_names']):
                qp[:, m.joint(prefix + name).qposadr[0]] = state[:, spec['offset'] + j]
        valid = np.isfinite(qp).all(axis=1)
        jumps = ((np.diff(times) <= 0) | (np.diff(times) >= .05)
                 | (np.linalg.norm(np.diff(qp[:, :3], axis=0), axis=1) > .05)
                 | (np.linalg.norm(np.diff(qp[:, 36:39], axis=0), axis=1) > .05))
        valid[1:] &= ~jumps
        if label == 'reference_w3':
            selected = times >= 10.
            qp, times, valid = qp[selected], times[selected], valid[selected]
        for role in (('blue',) if label == 'reference_w3' else ('red', 'blue')):
            rows = [features(q, role) for q in qp]
            a, pos, quat, opponent = [np.array([row[i] for row in rows]) for i in range(4)]
            raw = reward(a)
            near = valid & (a[:, 5] < .85)
            lower = a.copy()
            lower[:, 0] -= .01
            delta = reward(lower) - raw
            checks[label + '_' + role + '_coverage'] = bool(np.any(raw[valid] > 0))
            checks[label + '_' + role + '_direction'] = bool(np.all(delta[valid] >= -1e-12))
            key = label + '_' + role
            results[key] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                samples=int(valid.sum()), reset_or_invalid=int((~valid).sum()), near_samples=int(near.sum()),
                near_head_quantiles_m=np.quantile(a[near, 0], [.1, .5, .9]).tolist(),
                positive_fraction=float((raw[valid] > 0).mean()), near_positive_fraction=float((raw[near] > 0).mean()),
                raw_mean=float(raw[valid].mean()), raw_p95=float(np.quantile(raw[valid], .95)),
                lower_1cm_mean_delta=float(delta[near].mean()),
                weighted_frame_mean_0002=float(raw[valid].mean() * .002 * .02 * .8),
                weighted_frame_mean_002=float(raw[valid].mean() * .02 * .02 * .8))
            packets.update({key + '_features': a, key + '_pos': pos, key + '_quat': quat,
                            key + '_opponent': opponent, key + '_valid': valid})
            print(key, results[key], flush=True)
    q = qp[100].copy()
    f0 = features(q, 'red')[0]
    for yaw in (0., .7, 2.8):
        qq = q.copy()
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        for start in (0, 36):
            qq[start:start + 3] = rot @ qq[start:start + 3] + [3.4, -2.1, 0]
            mujoco.mju_mulQuat(qq[start + 3:start + 7], np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q[start + 3:start + 7])
        checks['rotation_' + str(yaw)] = bool(np.allclose(features(qq, 'red')[0], f0, atol=1e-10))
    checks['role_exchange'] = bool(np.allclose(features(np.r_[q[36:], q[:36]], 'blue')[0], f0, atol=1e-10))
    np.savez_compressed(OUT / 'samples.npz', **packets)
    summary = dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
        neutral_head_m=NEUTRAL, saturation_height_m=LOWER, head_geom_id=head_id,
        head_radius_m=float(m.geom_rbound[head_id]), floor_height_m=floor,
        initial_qpos=initial.qpos.tolist(), results=results,
        limitation='仅实际状态离线重算；不保证能出拳/回护/躲拳，无训练或新对局。')
    (OUT / 'mechanism.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(summary['status'], checks, flush=True)
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == '__main__':
    main()
