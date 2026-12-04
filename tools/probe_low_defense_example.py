import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import h5py
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_straight_cycle as base
from holoboxing.data.collection import MeasuredCollector, measured_state, pack_reference
from holoboxing.data.contract import CompetitionAssets, CompetitionHistory, target_from_world
from holoboxing.data.records import scene_layout
from holoboxing.data.robot import load_scene_model
from holoboxing.evaluation.runtime import representation as geom, ordered_topk
from holoboxing.evaluation.runtime.hand_rule_runtime import install
from holoboxing.evaluation.runtime.match_runtime import ResetPose
from holoboxing.data.common import sha256

OUT = Path(os.environ.get('HBOT_LOW_DEFENSE_OUT', '/mnt/hbotdata/tmp/low_defense_example_20261203'))
SOURCE = Path(os.environ.get('HBOT_LOW_DEFENSE_SOURCE', '/home/yjh/match_01M8S4E50K3CB07QZTQABH7TBP.hdf5'))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()))


def metrics(model, data, ids, floor):
    rows = []
    for role, prefix in enumerate(('p1_', 'p2_')):
        head_body = model.body(prefix+'head_link').id
        head_geom = np.flatnonzero(model.geom_bodyid == head_body)[0]
        head = data.geom_xpos[head_geom, 2]-floor
        torso = model.body(prefix+'torso_link').id
        r = data.xmat[torso].reshape(3, 3)
        heading = Rotation.from_quat(data.xquat[ids[role, 0]][[1, 2, 3, 0]]).as_euler('xyz')[2]
        forward = np.array([np.cos(heading), np.sin(heading), 0.])
        lean = np.degrees(np.arctan2(r[:, 2]@forward, r[2, 2]))
        rows.append([head, data.xpos[ids[role, 0], 2]-floor, data.xpos[torso, 2]-floor, np.linalg.norm(data.xpos[ids[role, 3], :2]-data.xpos[ids[role, 4], :2]), lean])
    return np.asarray(rows)


class Example(torch.nn.Module):
    def __init__(self, positions, rotations, duration=6., depth=1.):
        super().__init__()
        self.register_buffer('positions', torch.tensor(positions, dtype=torch.float32))
        self.register_buffer('rotations', torch.tensor(rotations, dtype=torch.float32))
        self.duration = duration
        self.depth = depth

    def forward(self, obs):
        pose = obs[:, 972+3:972+48].reshape(-1, 5, 9)
        pelvis = geom.project_xz(pose[:, 0, 3:])
        anchor = pose[:, 3:5, :3].mean(1)
        elapsed = 60.-obs[:, -2:-1]
        future = torch.arange(1, 6, device=obs.device, dtype=obs.dtype)*.02
        u = ((elapsed+future-4.)/self.duration).clamp(0., 1.)
        u = (u*u*(3.-2.*u)*self.depth)[:, :, None, None]
        target_p = self.positions[0]+u*(self.positions[1]-self.positions[0])
        target_r = self.rotations[0]+u*(self.rotations[1]-self.rotations[0])
        target_r = geom.project_xz(target_r)
        inverse = pelvis.transpose(-1, -2)[:, None, None]
        p = geom.rotate(inverse, anchor[:, None, None]+target_p)
        r = inverse@target_r
        return torch.cat((p, geom.rot_xz(r)), -1).flatten(1)


def prepare(duration, depth, directory, lean_deg=0.):
    assets = CompetitionAssets.load(base.ASSETS)
    model = load_scene_model(assets)
    names, roots, joints, ids = scene_layout(model)
    reset = ResetPose.load(assets.resources.initial_state)
    data = mujoco.MjData(model)
    for role, ((qi, _), (ji, _)) in enumerate(zip(roots, joints)):
        data.qpos[qi:qi+7] = reset.qpos[0, role, :7]
        data.qpos[ji] = reset.qpos[0, role, 7:][[reset.dof_names.index(n) for n in names]]
    mujoco.mj_forward(model, data)
    neutral_qpos = data.qpos.copy()
    p0, q0, _, _ = measured_state(model, data, ids)
    floor = model.geom('smpl_ring_baseLink').pos[2]+model.geom('smpl_ring_baseLink').size[2]
    with h5py.File(SOURCE) as f:
        meta = json.loads(f['meta/json'][()])
        frame = int(np.argmin(abs(f['frames/time'][:]-16.90)))
        row = f['frames/state'][frame]
    fields = meta['state_schema']['robots']['blue']['fields']
    def field(name):
        v = fields[name]
        return row[v['offset']:v['offset']+v['size']]
    qi = roots[0][0]
    data.qpos[qi:qi+3] = field('root_position')
    data.qpos[qi+3:qi+7] = field('root_quaternion')
    source_names = meta['state_schema']['robots']['blue']['joint_names']
    data.qpos[joints[0][0]] = field('joint_position')[[source_names.index(n) for n in names]]
    mujoco.mj_forward(model, data)
    source_metrics = metrics(model, data, ids, floor)[0]
    source_qpos = data.qpos.copy()
    source_yaw = Rotation.from_quat(data.qpos[qi+3:qi+7][[1, 2, 3, 0]]).as_euler('xyz')[2]
    neutral_yaw = Rotation.from_quat(q0[0, 0][[1, 2, 3, 0]]).as_euler('xyz')[2]
    yaw_change = Rotation.from_euler('z', neutral_yaw-source_yaw)
    data.qpos[qi:qi+3] = p0[0, 0]
    data.qpos[qi+3:qi+7] = (yaw_change*Rotation.from_quat(field('root_quaternion')[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
    mujoco.mj_forward(model, data)
    data.qpos[qi+2] += p0[0, 3:5, 2].mean()-data.xpos[ids[0, 3:5], 2].mean()
    mujoco.mj_forward(model, data)
    p1, q1, _, _ = measured_state(model, data, ids)
    h = geom.heading(torch.tensor(q0[0, 0])).numpy()
    positions = np.stack([(p[0]-p[0, 3:5].mean(0))@h for p in (p0, p1)])
    rotations = np.stack([geom.rot_xz(torch.tensor(h.T@Rotation.from_quat(q[0][:, [1, 2, 3, 0]]).as_matrix())).numpy() for q in (q0, q1)])
    if lean_deg:
        low_rotation = geom.project_xz(torch.tensor(rotations[1, 0])).numpy()
        rotations[1, 0] = geom.rot_xz(torch.tensor(low_rotation @ Rotation.from_euler('y', lean_deg, degrees=True).as_matrix())).numpy()
    np.savez_compressed(directory/'geometry.npz', neutral_qpos=neutral_qpos, source_qpos=source_qpos, relocated_qpos=data.qpos.copy(), position=np.stack((p0, p1)), quaternion=np.stack((q0, q1)), local_position=positions, local_rotation_xz=rotations)
    base.OUT = directory
    packed = lambda state: np.stack([np.r_[state[q:q+7], state[j]] for (q, _), (j, _) in zip(roots, joints)])
    if not (directory/'source_geometry.hdf5').exists():
        base.replay('source_geometry', np.stack([packed(neutral_qpos), packed(data.qpos.copy())]), ['SOURCE low defense geometry', 'official neutral'])
    module = Example(positions, rotations, duration, depth).eval()
    p, q, v, w = measured_state(model, data, ids)
    history = CompetitionHistory(1)
    obs = history.observe(*[torch.tensor(a[None], dtype=torch.float32) for a in (p, q, v, w)], torch.tensor([50.]), torch.zeros((1, 2)), reset=torch.tensor([True]), step=0)[0, :1]
    torch.onnx.export(module, obs, str(directory/'example.onnx'), input_names=['obs'], output_names=['target_pose'], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(directory/'example.onnx'))
    options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(directory/'example.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    output = session.run(None, {'obs':obs.numpy()})[0]
    error = float(np.max(abs(output-module(obs).detach().numpy())))
    assert output.shape == (1, 225) and np.isfinite(output).all() and error < 1e-5
    dump(directory/'prepare.json', {'source':str(SOURCE), 'source_frame':frame, 'source_time_s':16.90, 'source_metrics_head_pelvis_torso_width_lean':source_metrics, 'relocated_metrics':metrics(model, data, ids, floor), 'input_shape':[1,1097], 'output_shape':list(output.shape), 'ort_torch_max_error':error, 'training_rounds':0, 'transition_seconds':duration, 'depth':depth, 'lean_deg':lean_deg, 'expected':'4s neutral, smooth lowering then hold to 20s, no cross contacts', 'abnormal':'foot drift, poor pose tracking, low pelvis/torso', 'failure':'nonfinite, pelvis/torso below 0.30m or cross contact: development stop, not official KO', 'limitations':'Current heading and measured ankle midpoint anchor the target; sliding/turning changes the anchor. Programmatic example, not learned or certified stable.'})
    print('PREPARED', directory, 'source_metrics', source_metrics, 'ort_error', error, flush=True)
    return assets, session


def execute(assets, session, directory):
    install()
    original = ordered_topk.execution_source
    cache = Path(os.environ.get('HBOT_LOWER_CACHE', '/mnt/hbotdata/tmp/probe_straight_cycle_20261128/lower_ordered_external.onnx'))
    if not cache.exists():
        base.OUT = cache.parent
        base.prepare_execution_cache()
    lower = base.LOWER/'exported/model_10500.onnx'
    assert sha256(lower) == 'b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86'
    ordered_topk.execution_source = lambda path: str(cache) if Path(path).resolve() == lower.resolve() else original(path)
    stop = threading.Event()
    samples = []
    def monitor():
        with (directory/'resources.jsonl').open('w') as f:
            while not stop.is_set():
                text = subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
                value = {'time':time.time(), 'gpu_MiB':int(text) if text.isdigit() else None, 'pid':os.getpid()}
                samples.append(value); f.write(json.dumps(value)+'\n'); f.flush(); stop.wait(2)
    thread = threading.Thread(target=monitor, daemon=True); thread.start()
    collector = None
    rows = {k:[] for k in ('time','obs','action','qpos','qvel','joint_position','joint_target','position','quaternion','metrics','target_world_position','target_world_rotation')}
    reason = None
    error = None
    try:
        collector = c = MeasuredCollector(assets, base.LOWER)
        reset = ResetPose.load(assets.resources.initial_state)
        c.runtime._reset_scene(c.scene, reset, np.array([reset.dof_names.index(n) for n in c.names]))
        for policy in c.policies:
            policy.reset()
        neutral = np.load(directory/'geometry.npz')
        p0, q0 = neutral['position'][0], neutral['quaternion'][0]
        history = CompetitionHistory(1)
        print('READY', os.getpid(), flush=True)
        for frame in range(1001):
            t = frame*.02
            c.cpu.qpos[:] = c.scene.data.qpos; c.cpu.qvel[:] = c.scene.data.qvel
            mujoco.mj_forward(c.scene.model, c.cpu)
            p, q, v, w = measured_state(c.scene.model, c.cpu, c.point_ids)
            observation = history.observe(*[torch.tensor(a[None], dtype=torch.float32) for a in (p,q,v,w)], torch.tensor([60.-t]), torch.zeros((1,2)), reset=torch.tensor([frame==0]), step=frame)[0]
            red = session.run(None, {'obs':observation[:1].numpy()})[0][0]
            blue = target_from_world(torch.tensor(p[1:2], dtype=torch.float32), torch.tensor(q[1:2], dtype=torch.float32), torch.tensor(np.repeat(p0[None, 1:2], 5, 0).transpose(1,0,2,3), dtype=torch.float32), torch.tensor(np.repeat(q0[None, 1:2], 5, 0).transpose(1,0,2,3), dtype=torch.float32))[0]
            actions = torch.stack((torch.from_numpy(red), blue))
            world_p, world_r = geom.decode_output(torch.tensor(p, dtype=torch.float32), torch.tensor(q, dtype=torch.float32), actions)
            actual_metrics = metrics(c.scene.model, c.cpu, c.point_ids, c.floor)
            packed = np.stack([np.r_[c.cpu.qpos[qi:qi+7], c.cpu.qpos[ji]] for (qi,_),(ji,_) in zip(c.roots,c.joints)])
            for k, value in [('time',t),('obs',observation.numpy()),('action',actions.numpy()),('qpos',packed),('qvel',c.cpu.qvel.copy()),('joint_position',packed[:,7:]),('position',p),('quaternion',q),('metrics',actual_metrics),('target_world_position',world_p.numpy()),('target_world_rotation',world_r.numpy())]:
                rows[k].append(value)
            cross = []
            for contact in c.cpu.contact:
                roots = c.scene.model.body_rootid[c.scene.model.geom_bodyid[[contact.geom1, contact.geom2]]]
                if roots[0] and roots[1] and roots[0] != roots[1]: cross.append(float(contact.dist))
            if not np.isfinite(p).all() or np.min(actual_metrics[:, 1:3]) < .30:
                reason = 'development stop: nonfinite or pelvis/torso below 0.30m'
            if cross: reason = 'development stop: cross-fighter contact'
            if reason or frame == 1000:
                rows['joint_target'].append(np.full((2,29), np.nan)); break
            c.scene.prepare_actor_observation()
            targets = []
            for role, policy in enumerate(c.policies):
                ref = pack_reference(c.schema, actions[role].to(c.device), float(p[role,0,2]), out=c.references[role])
                _, joint, _, _ = policy.act(reference_qpos=ref, kinematics=None, fighter=role)
                targets.append(joint)
            rows['joint_target'].append(np.asarray(targets))
            c.scene.stage_pair_joint_targets(np.asarray(targets)[None]); c.scene.step_reference_frame()
            c.scene.drain_reference_frame_qpos()
            c.scene.contact_samples(sim_time_s=np.asarray([(frame+1)/50]))
            if frame % 100 == 0: print('FRAME', frame, 'metrics', actual_metrics.tolist(), flush=True)
    except BaseException:
        error = traceback.format_exc()
        (directory/'error.txt').write_text(error)
        raise
    finally:
        stop.set(); thread.join()
        if collector is not None: collector.close()
        if rows['time']:
            while len(rows['joint_target']) < len(rows['time']):
                rows['joint_target'].append(np.full((2,29), np.nan))
            arrays = {k:np.asarray(v) for k,v in rows.items()}
            np.savez_compressed(directory/'teacher.npz', **arrays)
            with h5py.File(directory/'teacher.hdf5', 'w') as f:
                f.attrs['metric_columns'] = json.dumps(['head_height_m','pelvis_height_m','torso_height_m','foot_width_m','torso_forward_lean_deg'])
                f.attrs['programmatic_example'] = True
                f.attrs['training_rounds'] = 0
                f.attrs['joint_names'] = json.dumps(list(collector.names))
                for k, value in arrays.items(): f.create_dataset(k, data=value, compression='gzip')
            base.OUT = directory
            base.replay('replay', arrays['qpos'], ['programmatic ONNX low defense', 'official neutral fixed10500'])
            from holoboxing.evaluation.replay_schema import read_replay
            replay = read_replay(directory/'replay.hdf5')
            replay.meta['source'] = {'probe':'LOW-DEFENSE-EXAMPLE', 'initialization':'official reset, no subsequent state overwrite', 'source_match':str(SOURCE), 'source_time_s':16.90, 'reset_inside_cycle':False, 'lower_source_sha256':sha256(lower)}
            replay.meta['red'].update(model_sha256=sha256(directory/'example.onnx'), controller_kind='programmatic_onnx_with_fixed10500')
            replay.meta['blue'].update(controller_kind='official_neutral_with_fixed10500')
            with h5py.File(directory/'replay.hdf5', 'r+') as file:
                file['meta/json'][()] = json.dumps(replay.meta, ensure_ascii=False, allow_nan=False)
            dump(directory/'result.json', {'status':'ERROR' if error else ('FAIL' if reason else 'COMPLETE'), 'error':error, 'reason':reason, 'duration_s':rows['time'][-1], 'samples':len(rows['time']), 'last_metrics':rows['metrics'][-1], 'minimum_metrics':arrays['metrics'].min(0), 'hold_mean_metrics':arrays['metrics'][arrays['time']>=10].mean(0) if np.any(arrays['time']>=10) else None, 'pelvis_world_displacement_xy_m':(arrays['position'][-1,:,0,:2]-arrays['position'][0,:,0,:2]), 'pelvis_max_world_displacement_xy_m':np.linalg.norm(arrays['position'][:,:,0,:2]-arrays['position'][0,:,0,:2],axis=-1).max(0), 'position_memory':'No world-position memory: the anchor follows current measured ankle midpoint; physical state is never overwritten after the official reset.', 'head_measurement':'head mesh geometry center above ring floor; head_link body origin is not the physical head center', 'peak_gpu_MiB':max((s['gpu_MiB'] or 0 for s in samples), default=0), 'execution':'same exported ONNX via ONNX Runtime and CompetitionHistory at every red control frame', 'training_rounds':0, 'lower_source_sha256':sha256(lower), 'lower_graph_sha256':sha256(cache), 'lower_weights_sha256':sha256(cache.parent/'lower_weights.bin'), 'official_match':False})
            print('RESULT', 'ERROR' if error else ('FAIL' if reason else 'COMPLETE'), rows['time'][-1], reason, flush=True)
        elif error:
            dump(directory/'result.json', {'status':'ERROR', 'error':error, 'samples':0, 'duration_s':0., 'official_match':False, 'training_rounds':0})
    return 2 if reason else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--duration', type=float, default=6.)
    parser.add_argument('--depth', type=float, default=1.)
    parser.add_argument('--lean-deg', type=float, default=0.)
    parser.add_argument('--label', default='')
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = OUT/args.label if args.label else OUT
    directory.mkdir(parents=True, exist_ok=True)
    try:
        assets, session = prepare(args.duration, args.depth, directory, args.lean_deg)
        return execute(assets, session, directory) if args.execute else 0
    except BaseException:
        error = traceback.format_exc()
        (directory/'error.txt').write_text(error)
        result = json.loads((directory/'result.json').read_text()) if (directory/'result.json').exists() else {'samples':0, 'duration_s':0., 'official_match':False, 'training_rounds':0}
        result.update(status='ERROR', error=error)
        dump(directory/'result.json', result)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
