#!/usr/bin/env python3
import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
HOLO = Path(os.environ.get('HBOT_HOLO', '/mnt/hbotdata/tmp/HoloMotion'))
sys.path.insert(0, str(HOLO))
from holoboxing.data.contract import CompetitionAssets, target_from_world
from holoboxing.data.records import motion_kinematics
from holoboxing.data.robot import load_scene_model
from holoboxing.data.collection import MeasuredCollector, measured_state, shared_translation, pack_reference, lower_identity
from holoboxing.data.common import sha256

OUT = Path('/mnt/hbotdata/tmp/probe_straight_cycle_20261128')
ASSETS = HOLO / 'thirdparties/HoloMotion_assets/holoboxing'
LOWER = HOLO / 'models/holomotion-v2'
RAW = HOLO / 'holoboxing/data/raw/RoboStriker/boxing_20251226'
SPLIT = Path('/mnt/hbotdata/tmp/amp_punch2/amp-data/prepared/manifest.json')
SEEDS = {'046': (16.16, 19.5), '022': (4.36, 5.2), '042': (14.22, 15.7), '043': (17.46, 18.36)}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item()))


def prepare_execution_cache():
    import hashlib
    import mmap
    import onnx
    from holoboxing.evaluation.runtime import ordered_topk
    source = LOWER/'exported/model_10500.onnx'
    graph_path = OUT/'lower_ordered_external.onnx'
    weights_path = OUT/'lower_weights.bin'
    digest = hashlib.sha256()
    with source.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data, weights_path.open('wb') as weights:
        def read_int(pos):
            value = shift = 0
            while True:
                byte = data[pos]; pos += 1
                value |= (byte & 127) << shift
                if byte < 128:
                    return value, pos
                shift += 7
        def encode(value):
            result = bytearray()
            while value > 127:
                result.append((value & 127) | 128); value >>= 7
            result.append(value)
            return bytes(result)
        def transform(begin, end, kind):
            result = bytearray(); pos = begin; external = None
            children = {'model': {7:'graph'}, 'graph': {1:'node',5:'tensor'}, 'node': {5:'attribute'}, 'attribute': {5:'tensor',6:'graph',10:'tensor',11:'graph'}}
            while pos < end:
                start = pos; tag, pos = read_int(pos); field, wire = tag >> 3, tag & 7
                if wire == 0:
                    _, pos = read_int(pos)
                elif wire in (1,5):
                    pos += 8 if wire == 1 else 4
                elif wire == 2:
                    size, payload = read_int(pos); pos = payload+size
                    if kind == 'tensor' and field == 9 and size > 4096:
                        offset = weights.tell()
                        for chunk in range(payload,pos,1024*1024):
                            block = data[chunk:min(pos,chunk+1024*1024)]
                            weights.write(block); digest.update(block)
                        external = (offset,size)
                        continue
                    child = children.get(kind,{}).get(field)
                    if child:
                        body = transform(payload,pos,child)
                        result.extend(encode(tag)+encode(len(body))+body)
                        continue
                else:
                    raise RuntimeError(f'Unexpected protobuf wire {wire}')
                result.extend(data[start:pos])
            if external:
                tensor = onnx.TensorProto(); tensor.ParseFromString(bytes(result))
                tensor.data_location = onnx.TensorProto.EXTERNAL
                for key,value in [('location',weights_path.name),('offset',str(external[0])),('length',str(external[1]))]:
                    item = tensor.external_data.add(); item.key=key; item.value=value
                return tensor.SerializeToString()
            return bytes(result)
        small = transform(0,len(data),'model')
    model = onnx.ModelProto(); model.ParseFromString(small)
    original_to_array = ordered_topk.numpy_helper.to_array
    def external_to_array(tensor, *args, **kwargs):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            fields = {item.key:item.value for item in tensor.external_data}
            return np.memmap(OUT/fields['location'], mode='r', dtype=onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type), offset=int(fields['offset']), shape=tuple(tensor.dims))
        return original_to_array(tensor, *args, **kwargs)
    ordered_topk.numpy_helper.to_array = external_to_array
    try:
        model = ordered_topk.ordered_model(model)
    finally:
        ordered_topk.numpy_helper.to_array = original_to_array
    assert model is not None
    changed = 1
    onnx.save_model(model, str(graph_path))
    onnx.checker.check_model(str(graph_path))
    dump(OUT/'lower_cache_identity.json', {'source_sha256':sha256(source),'external_weights_sha256':digest.hexdigest(),'external_weights_bytes':weights_path.stat().st_size,'graph_sha256':sha256(graph_path),'official_topk_rewrites':changed,'weight_conversion':'raw_data byte-for-byte externalization, no numeric conversion','shared_session':True})
    print('CACHE_READY',graph_path,weights_path.stat().st_size,flush=True)
    ordered_topk.execution_source = lambda path: str(graph_path) if Path(path).resolve() == source.resolve() else str(path)


def arm_positions(model, trajectory):
    from holoboxing.data.records import scene_layout
    _, roots, joints, _ = scene_layout(model)
    ids = [model.body('p1_' + side + '_' + part + '_link').id for side in ('left', 'right') for part in ('shoulder_pitch', 'elbow', 'wrist_yaw')]
    data = mujoco.MjData(model)
    result = []
    for f in range(len(trajectory['root_position'])):
        qi = roots[0][0]
        data.qpos[qi:qi+3] = trajectory['root_position'][f, 0]
        data.qpos[qi+3:qi+7] = trajectory['root_quaternion'][f, 0]
        data.qpos[joints[0][0]] = trajectory['joint_position'][f, 0]
        mujoco.mj_forward(model, data)
        result.append(data.xpos[ids].copy().reshape(2, 3, 3))
    return np.asarray(result)


def local_arm(arms, quaternion):
    rot = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
    delta = arms[:, :, 2] - arms[:, :, 0]
    local = np.einsum('fji,fsj->fsi', rot, delta)
    extension = np.linalg.norm(delta, axis=-1) / (np.linalg.norm(arms[:, :, 1]-arms[:, :, 0], axis=-1) + np.linalg.norm(arms[:, :, 2]-arms[:, :, 1], axis=-1))
    return local, extension


def select(assets):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(SPLIT.read_text())
    splits = {r['source']: r['split'] for r in manifest['records']}
    model = load_scene_model(assets)
    candidates = []
    scanned = []
    for number, interval in SEEDS.items():
        path = RAW / f'kangning-{number}.npz'
        if splits.get(path.name) != 'train':
            scanned.append({'source': path.name, 'split': splits.get(path.name), 'excluded': True})
            continue
        arrays, trajectory = motion_kinematics(assets, path)
        arms = arm_positions(model, trajectory)
        local, ext = local_arm(arms, trajectory['root_quaternion'][:, 0])
        scanned.append({'source': path.name, 'split': 'train', 'frames_50hz': len(local), 'source_fps': float(np.load(path)['fps'].item())})
        for side in range(2):
            x = local[:, side, 0]
            peaks, _ = find_peaks(x, prominence=.15, distance=15)
            for p in peaks:
                if not interval[0]-.5 <= p/50 <= interval[1]+.5:
                    continue
                left = max(5, p-60)
                right = min(len(x)-11, p+60)
                a = left + int(np.argmin(x[left:p]))
                b = p+1 + int(np.argmin(x[p+1:right+1]))
                rise, retract = float(x[p]-x[a]), float(x[p]-x[b])
                lateral = float(abs(local[p, side, 1]))
                if ext[p, side] < .85 or x[p] < .25 or min(rise, retract) < .15 or lateral > .75*x[p] or not .20 <= (b-a)/50 <= 2.4:
                    continue
                candidates.append({'source': str(path), 'source_sha256': sha256(path), 'split': 'train', 'side': ['left','right'][side], 'side_index': side, 'cycle_start_frame': a, 'peak_frame': int(p), 'cycle_end_frame': b, 'window_start_frame': a-5, 'window_end_frame': b+5, 'source_start_s': a/50, 'source_peak_s': p/50, 'source_end_s': b/50, 'context_before_s': .1, 'context_after_s': .1, 'extension_peak': float(ext[p,side]), 'forward_peak_m': float(x[p]), 'advance_m': rise, 'retract_m': retract, 'lateral_peak_m': lateral})
    chosen = []
    for side in ('left', 'right'):
        rows = sorted([r for r in candidates if r['side'] == side], key=lambda r: min(r['advance_m'],r['retract_m']), reverse=True)
        chosen.extend(rows[:2])
    for i, row in enumerate(chosen):
        row['id'] = f'cycle_{i+1:02d}_{row["side"]}'
    report = {'probe': 'PROBE-STRAIGHT-01', 'split_manifest': str(SPLIT), 'split_manifest_sha256': sha256(SPLIT), 'scan_scope': scanned, 'conditions': {'control_hz':50, 'minimum_peak_prominence_m':.15, 'minimum_extension':.85, 'minimum_forward_m':.25, 'minimum_advance_and_retract_m':.15, 'maximum_lateral_over_forward':.75, 'cycle_duration_s':[.20,2.4], 'boundary_search_radius_s':1.2, 'context_s':.1, 'future_frames': [1,2,3,4,5], 'seed_intervals_s': SEEDS}, 'all_candidates': candidates, 'selected':chosen}
    dump(OUT/'candidates.json', report)
    print('SELECTED', json.dumps(chosen, default=lambda v: v.item()), flush=True)
    if len(chosen) != 4:
        raise RuntimeError('Need two measured complete cycles per side; stopping before execution')


def replay(name, qstates, names):
    from holoboxing.evaluation.replay_schema import read_replay, write_replay, ReplayData
    template = read_replay(os.environ.get('HBOT_REPLAY_TEMPLATE', '/mnt/hbotdata/tmp/probe61_stability_20261127/61b_policy/replay.hdf5'))
    meta = copy.deepcopy(template.meta)
    n = len(qstates)
    meta.update(development_only=True, official=False, frame_count=n, duration_seconds=(n-1)*.02)
    meta['source'] = {'probe':'PROBE-STRAIGHT-01', 'initialization':'source pose and source velocity; reference tracking only', 'reset_inside_cycle':False}
    meta['result'] = {'score_red':0,'score_blue':0,'winner':'draw','probe_outcome':'unfinished'}
    state = np.zeros((n,200))
    for role, side in enumerate(('red','blue')):
        meta[side]['name'] = names[role]
        meta[side]['model_sha256'] = 'b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86'
        meta[side]['controller_kind'] = 'source_reference' if 'SOURCE' in names[role] else 'fixed_lower_reference_tracking'
        for key, values in [('root_position',qstates[:,role,:3]),('root_quaternion',qstates[:,role,3:7]),('joint_position',qstates[:,role,7:])]:
            field = meta['state_schema']['robots'][side]['fields'][key]
            state[:,field['offset']:field['offset']+field['size']] = values
    write_replay(OUT/f'{name}.hdf5', ReplayData(meta=meta,time=np.arange(n)*.02,state=state,score=np.zeros((n,2)),rounds=np.ones(n,np.int32),events=[]))


def execute(assets):
    prepare_execution_cache()
    selected = json.loads((OUT/'candidates.json').read_text())['selected']
    assert lower_identity(LOWER)['exported/model_10500.onnx'] == 'b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86'
    stop = threading.Event()
    samples = []
    def monitor():
        with (OUT/'vram.csv').open('w') as stream:
            while not stop.is_set():
                text = subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
                if text.isdigit():
                    samples.append(int(text)); stream.write(f'{time.time()},{text}\n'); stream.flush()
                stop.wait(2)
    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    collector = MeasuredCollector(assets, LOWER)
    results = []
    try:
        for row in selected:
            arrays, trajectory = motion_kinematics(assets, row['source'])
            start, end = row['window_start_frame'], row['window_end_frame']
            opponent = trajectory['standing_qpos']
            shift_opp = np.array([2.,2.,0.]) + trajectory['root_position'][start,0] - opponent[:3]
            shift_opp[2] = 0
            opponent[:3] += shift_opp
            arrays['position'][:,1] += torch.tensor(shift_opp,dtype=torch.float32)
            collector.reset(trajectory,start)
            initial_actual = initial_reference = None
            actual_arms, reference_arms, actual_root, reference_root, qstates, refstates, shifts = [],[],[],[],[],[],[]
            low_frames = []; roundtrip = 0.
            model = collector.scene.model
            armids = [model.body('p1_'+s+'_'+p+'_link').id for s in ('left','right') for p in ('shoulder_pitch','elbow','wrist_yaw')]
            source_arms = arm_positions(model,trajectory)
            for frame in range(start,end+1):
                collector.cpu.qpos[:] = collector.scene.data.qpos
                collector.cpu.qvel[:] = collector.scene.data.qvel
                mujoco.mj_forward(model,collector.cpu)
                state = measured_state(model,collector.cpu,collector.point_ids)
                pos, quat, _, _ = state
                if not np.isfinite(pos).all():
                    raise RuntimeError('Nonfinite state')
                low = bool(np.minimum(pos[0,0,2],collector.cpu.xpos[collector.torso[0],2]) < collector.floor+.3)
                if low: low_frames.append(frame)
                actual_arms.append(collector.cpu.xpos[armids].copy().reshape(2,3,3))
                reference_arms.append(source_arms[frame])
                actual_root.append(np.r_[pos[0,0],quat[0,0]])
                reference_root.append(np.r_[trajectory['root_position'][frame,0],trajectory['root_quaternion'][frame,0]])
                pair = []
                for (qi,_),(ji,_) in zip(collector.roots,collector.joints):
                    pair.append(np.r_[collector.cpu.qpos[qi:qi+7],collector.cpu.qpos[ji]])
                qstates.append(pair)
                refstates.append([np.r_[trajectory['root_position'][frame,0],trajectory['root_quaternion'][frame,0],trajectory['joint_position'][frame,0]],trajectory['standing_qpos'].copy()])
                reference_pelvis = arrays['position'][frame,:,0].numpy()
                if initial_actual is None:
                    initial_actual, initial_reference = pos[:,0].copy(), reference_pelvis.copy()
                shift = shared_translation(pos[:,0],reference_pelvis,initial_actual,initial_reference)
                shifts.append(shift)
                future = torch.arange(frame+1,frame+6)
                world = arrays['position'][future] + torch.tensor(shift,dtype=torch.float32)
                target = target_from_world(torch.tensor(pos,dtype=torch.float32),torch.tensor(quat,dtype=torch.float32),world.transpose(0,1),arrays['quaternion'][future].transpose(0,1))
                if low or frame == end:
                    break
                collector.scene.prepare_actor_observation()
                jt = []
                for role, policy in enumerate(collector.policies):
                    reference = pack_reference(collector.schema,target[role].to(collector.device),float(pos[role,0,2]),out=collector.references[role])
                    restored = collector.schema.to_targets(reference.cpu().numpy(),pos[role,0],quat[role,0])
                    roundtrip = max(roundtrip,float(np.abs(restored.future_positions-world[:,role].numpy()).max()))
                    _, joint_target, _, _ = policy.act(reference_qpos=reference,kinematics=None,fighter=role)
                    jt.append(joint_target)
                collector.scene.stage_pair_joint_targets(np.asarray(jt)[None])
                collector.scene.step_reference_frame()
                collector.scene.drain_reference_frame_qpos()
                collector.scene.contact_samples(sim_time_s=np.asarray([(frame-start+1)/50]))
            aa, rr = np.asarray(actual_arms), np.asarray(reference_arms)
            ar, re = np.asarray(actual_root), np.asarray(reference_root)
            al, ae = local_arm(aa,ar[:,3:]); rl, rex = local_arm(rr,re[:,3:])
            side = row['side_index']; peak = int(np.argmax(al[:,side,0])); p = row['peak_frame']-start
            a = row['cycle_start_frame']-start; b = min(row['cycle_end_frame']-start,len(al)-1)
            actual_advance = float(al[peak,side,0]-al[a,side,0]); actual_retract = float(al[peak,side,0]-al[b,side,0])
            wrist_error = np.linalg.norm(aa[:,side,2]-(rr[:,side,2]+np.asarray(shifts)),axis=-1)
            root_error = np.linalg.norm(ar[:,:3]-(re[:,:3]+np.asarray(shifts)),axis=-1)
            result = {'id':row['id'],'side':row['side'],'frames':len(al),'source_frames':[start,start+len(al)-1],'reset_inside_cycle':False,'low_height_frames':low_frames,'minimum_pelvis_height_m':float(ar[:,2].min()),'reference_advance_m':row['advance_m'],'reference_retract_m':row['retract_m'],'actual_advance_m':actual_advance,'actual_retract_m':actual_retract,'actual_lateral_peak_m':float(abs(al[peak,side,1])),'actual_extension_at_peak':float(ae[peak,side]),'peak_delay_s':(peak-p)/50,'wrist_world_error_p50_m':float(np.median(wrist_error)),'wrist_world_error_max_m':float(wrist_error.max()),'root_world_error_max_m':float(root_error.max()),'target_roundtrip_max_m':roundtrip,'reference_peak_forward_m':row['forward_peak_m'],'actual_peak_forward_m':float(al[peak,side,0]),'tracking_gate':'PASS' if not low_frames and actual_advance>=.10 and actual_retract>=.10 and roundtrip<3e-5 else 'FAIL'}
            np.savez_compressed(OUT/f'{row["id"]}_trace.npz',actual_arms=aa,reference_arms=rr,actual_root=ar,reference_root=re,shift=shifts,actual_qpos=qstates,reference_qpos=refstates,actual_local_arm=al,reference_local_arm=rl)
            replay(row['id']+'_actual',np.asarray(qstates),['EXECUTED red; source initialized','remote standing opponent'])
            replay(row['id']+'_reference',np.asarray(refstates),['SOURCE reference red','remote standing opponent'])
            compare = np.asarray(qstates).copy(); compare[:,1] = np.asarray(refstates)[:,0]; compare[:,1,1] += 1.2
            replay(row['id']+'_compare',compare,['EXECUTED red','SOURCE blue; shifted +1.2m y'])
            results.append(result)
            dump(OUT/'metrics.json',{'probe':'PROBE-STRAIGHT-01','results':results,'lower_identity':collector.recipe['lower_identity'],'initialization':'source position, joints and velocities; not autonomous policy','gate_definition':'No low pelvis/torso < floor+0.30m; actual advance/retract >=0.10m; target roundtrip <3e-5m. Engineering tracking gate only, not official scoring/KO.','whole_gpu_memory_peak_MiB':max(samples) if samples else None})
            print('REPLAY',row['id'],json.dumps(result),flush=True)
            if result['tracking_gate']=='FAIL':
                print('STOP: mechanism tracking gate failed; no further cycles',flush=True)
                return 1
    finally:
        collector.close(); stop.set(); thread.join()
    print('COMPLETE',len(results),'cycles',flush=True)
    return 0


def serve():
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    root = OUT/'viewer'
    root.mkdir(exist_ok=True)
    for item in (HOLO/'holoboxing/evaluation/viewer/dist').iterdir():
        if not (root/item.name).exists(): (root/item.name).symlink_to(item)
    for rel in ['assets/g1-boxing','replay/assets/g1-boxing']:
        target = root/rel; target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): target.symlink_to(ASSETS)
    for path in OUT.glob('*.hdf5'):
        if not (root/path.name).exists(): (root/path.name).symlink_to(path)
    if not (root/'replay.hdf5').exists(): (root/'replay.hdf5').symlink_to(OUT/'cycle_01_left_compare.hdf5')
    print('http://localhost:8121/',flush=True)
    ThreadingHTTPServer(('0.0.0.0',8121),partial(SimpleHTTPRequestHandler,directory=str(root))).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['select','execute','serve'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == 'serve': serve()
    else:
        assets = CompetitionAssets.load(ASSETS)
        if args.mode == 'select': select(assets)
        else: sys.exit(execute(assets))
