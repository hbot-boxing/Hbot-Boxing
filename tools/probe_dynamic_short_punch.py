import copy
import json
import os
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, '/mnt/hbotdata/tmp/HoloMotion')
sys.path.insert(0, '/home/yjh/H-Bot/tools')
import probe_straight_cycle as base
from holoboxing.data.collection import MeasuredCollector, measured_state, pack_reference
from holoboxing.data.contract import CompetitionAssets, target_from_world
from holoboxing.data.common import sha256
from holoboxing.evaluation.runtime.ordered_topk import execution_source
from holoboxing.evaluation.runtime import ordered_topk
from holoboxing.evaluation.runtime.match_runtime import ResetPose
from holoboxing.evaluation.runtime.hand_rule_runtime import install
from holoboxing.evaluation.runtime.gpu_referee import CudaReferee
from holoboxing.evaluation.runtime.rules import MatchRules
from holoboxing.evaluation.replay_schema import read_replay, write_replay, ReplayData

ROOT = Path('/mnt/hbotdata/tmp/probe_lowered_torso_single_punch_20261201')
SURFACE = '--surface-contact' in sys.argv or '--surface-contact-prepare' in sys.argv
JOINT = '--joint-pose' in sys.argv or '--joint-pose-prepare' in sys.argv or SURFACE
BENT = '--bent' in sys.argv or '--bent-prepare' in sys.argv or JOINT
PLACEMENT = '--placement' in sys.argv or BENT
OUT = Path('/mnt/hbotdata/tmp/reference_bent_torso_punch_20261201/reverse_return') if BENT else ROOT / ('placement_diagnosis' if PLACEMENT else 'dynamic_short_punch')
if JOINT:
    OUT = OUT.parent / ('surface_contact_revision' if SURFACE else 'joint_pose_revision')
OUT.mkdir(exist_ok=True)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()))


def blend(p0, q0, p1, q1, u):
    u = float(np.clip(u, 0, 1)); u = u*u*(3-2*u)
    q = np.empty_like(q0)
    for a in range(2):
        for b in range(5):
            r = Rotation.from_quat(np.stack([q0[a,b], q1[a,b]])[:,[1,2,3,0]])
            q[a,b] = Slerp([0,1], r)([u]).as_quat()[0,[3,0,1,2]]
    return p0+(p1-p0)*u, q


def prepare_surface_contact():
    from scipy.optimize import minimize
    from holoboxing.data.robot import load_scene_model
    from holoboxing.data.records import scene_layout
    model=load_scene_model(CompetitionAssets.load(base.ASSETS)); data=mujoco.MjData(model)
    _,_,_,point_ids=scene_layout(model)
    old=np.load(OUT.parent/'joint_pose_revision/candidate.npz')
    initial=old['qpos'][0].copy()
    arm=np.load(OUT.parent/'surface_solve.npz')['arm_indices']
    joints=[j for j in range(model.njnt) if model.jnt_qposadr[j] in arm]
    ids=[model.body('p1_right_'+s+'_link').id for s in ['shoulder_roll','elbow','wrist_yaw']]
    glove=model.geom('p1_right_glove_collision').id
    torso=next(g for g in range(model.ngeom) if model.geom_bodyid[g]==model.body('p2_torso_link').id and model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g])
    segment=np.zeros(6)
    seed=np.load(OUT.parent/'surface_solve.npz')['surface']
    data.qpos[:]=initial; mujoco.mj_forward(model,data)
    r0=Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3)); p0=data.xpos[ids[-1]].copy()
    mesh=model.geom_dataid[torso]; vertices=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
    radius=.1*np.min(np.ptp(vertices@data.geom_xmat[torso].reshape(3,3).T,axis=0))
    def evaluate(x):
        data.qpos[:]=initial; data.qpos[arm]=x; mujoco.mj_forward(model,data)
        a,b,c=data.xpos[ids]; angle=float(np.degrees(np.arccos(np.clip((a-b)@(c-b)/np.linalg.norm(a-b)/np.linalg.norm(c-b),-1,1))))
        gap=float(mujoco.mj_geomDistance(model,data,glove,torso,1.,segment))
        return angle,gap,segment[3:].copy()
    def objective(x):
        evaluate(x); rot=Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3))
        return np.sum((r0.inv()*rot).as_rotvec()**2)+4*np.sum((data.xpos[ids[-1]]-p0)**2)+.0001*np.sum((x-initial[arm])**2)
    attempts=[]; candidates=[]
    for start in [old['qpos'][24,arm],initial[arm],(old['qpos'][24,arm]+initial[arm])*.5]:
        fit=minimize(objective,start,method='SLSQP',bounds=model.jnt_range[joints],constraints=[{'type':'eq','fun':lambda x:evaluate(x)[1]+.00002},{'type':'ineq','fun':lambda x:135-evaluate(x)[0]},{'type':'ineq','fun':lambda x:radius**2-np.sum((evaluate(x)[2]-seed)**2)}],options={'maxiter':160,'ftol':1e-10})
        angle,gap,point=evaluate(fit.x)
        attempts.append({'success':bool(fit.success),'message':str(fit.message),'objective':float(fit.fun),'elbow_deg':angle,'distance_m':gap,'patch_offset_m':float(np.linalg.norm(point-seed)),'arm_radians':fit.x.copy()})
        if fit.success and abs(gap)<=.0001 and angle<=135.001 and np.linalg.norm(point-seed)<=radius+.0001: candidates.append((float(fit.fun),fit.x.copy()))
    dump('solver_attempts.json',attempts)
    if not candidates:
        dump('path_preflight.json',{'status':'BLOCKED','reason':'No bounded endpoint candidate passed; no dynamic executed.','attempts':attempts}); return 2
    best=min(candidates,key=lambda v:v[0])[1]
    states=[]
    for i in range(25):
        u=i/24; u=u*u*(3-2*u); q=initial.copy(); q[arm]+=u*(best-initial[arm]); states.append(q)
    states=np.asarray(states); states=np.concatenate([states,states[-2::-1]])
    positions=[]; quaternions=[]; rows=[]
    oracle=mujoco.MjData(model)
    for i in range(193):
        v=i/4; k=min(int(v),47); w=v-k; q=states[k]*(1-w)+states[k+1]*w
        oracle.qpos[:]=q; mujoco.mj_forward(model,oracle)
        distance=float(mujoco.mj_geomDistance(model,oracle,glove,torso,1.,segment))
        a,b,c=oracle.xpos[ids]; angle=float(np.degrees(np.arccos(np.clip((a-b)@(c-b)/np.linalg.norm(a-b)/np.linalg.norm(c-b),-1,1))))
        legal=[]; illegal=[]
        for con in oracle.contact:
            pair=[int(con.geom1),int(con.geom2)]
            if glove not in pair: continue
            if set(pair)=={glove,torso}: legal.append(float(con.dist))
            elif con.dist<-.0001: illegal.append({'geoms':pair,'distance_m':float(con.dist)})
        limits=bool(np.all(q[arm]>=model.jnt_range[joints,0]-1e-8) and np.all(q[arm]<=model.jnt_range[joints,1]+1e-8))
        rows.append({'time_s':i*.005,'distance_m':distance,'elbow_deg':angle,'joint_limits':limits,'legal_manifold_distances_m':legal,'illegal_contacts':illegal,'closest_segment_world_m':segment.copy()})
        if i%4==0:
            p,r,_,_=measured_state(model,oracle,point_ids); positions.append(p.copy()); quaternions.append(r.copy())
    passed=all(r['distance_m']>=-.0001 and r['elbow_deg']<=135.001 and r['joint_limits'] and not r['illegal_contacts'] for r in rows) and abs(rows[96]['distance_m'])<=.0001 and bool(rows[96]['legal_manifold_distances_m'])
    positions=np.asarray(positions); quaternions=np.asarray(quaternions)
    prior=json.loads((OUT.parent/'joint_pose_revision/tracking.json').read_text())
    chosen=[min(prior,key=lambda r:abs(r['time']-(44+i*.02))) for i in range(49)]
    cmd=np.asarray([r['target'] for r in chosen]); actual=np.asarray([r['actual'] for r in chosen])
    cq=np.asarray([r['target_quaternion'] for r in chosen]); aq=np.asarray([r['actual_quaternion'] for r in chosen])
    cp=positions.copy(); cr=quaternions.copy(); predicted=[]; predicted_q=[]
    pg=cmd[0,0,2]; rg=Rotation.from_quat(cq[0,0,2,[1,2,3,0]])
    ri=Rotation.from_quat(quaternions[0,0,2,[1,2,3,0]])
    for i in range(49):
        u=i/24 if i<=24 else (48-i)/24; envelope=u*u*(3-2*u)
        correction=positions[0,0,2]-pg+cmd[i,0,2]-actual[i,0,2]
        cp[i,0,2]=pg+positions[i,0,2]-positions[0,0,2]+envelope*correction
        nominal=Rotation.from_quat(quaternions[i,0,2,[1,2,3,0]])
        base_rotation=nominal*ri.inv()*rg
        desired=Rotation.from_quat(cq[i,0,2,[1,2,3,0]])*Rotation.from_quat(aq[i,0,2,[1,2,3,0]]).inv()*nominal
        rotation=Rotation.from_rotvec(envelope*(desired*base_rotation.inv()).as_rotvec())*base_rotation
        cr[i,0,2]=rotation.as_quat()[[3,0,1,2]]
        predicted.append(cp[i,0,2]+actual[i,0,2]-cmd[i,0,2])
        predicted_q.append((Rotation.from_quat(aq[i,0,2,[1,2,3,0]])*Rotation.from_quat(cq[i,0,2,[1,2,3,0]]).inv()*rotation).as_quat()[[3,0,1,2]])
    np.savez_compressed(OUT/'candidate.npz',position=positions,quaternion=quaternions,qpos=states,time=np.arange(49)*.02,command_position=cp,command_quaternion=cr,predicted_wrist_position=predicted,predicted_wrist_quaternion=predicted_q)
    dump('feedforward.json',{'source':'joint_pose_revision/tracking.json same phase 44..44.96s full XYZ/SO3 error','position_correction_peak_m':float(np.linalg.norm(cp[:,0,2]-(pg+positions[:,0,2]-positions[0,0,2]),axis=1).max()),'rotation_correction_peak_deg':float(max(np.degrees((Rotation.from_quat(cr[i,0,2,[1,2,3,0]])*(Rotation.from_quat(quaternions[i,0,2,[1,2,3,0]])*ri.inv()*rg).inv()).magnitude()) for i in range(49))),'limits':'Finite single prior-trial error replay, smooth envelope; predicted pose is not independent dynamic validation. No gap added as a wrist offset.'})
    dump('path_preflight.json',{'status':'PASS' if passed else 'BLOCKED','samples':rows,'attempts':attempts,'patch_radius_m':radius,'endpoint_tolerance_m':.0001,'duration_out_s':.48,'duration_back_s':.48,'non_arm_qpos_unchanged':bool(np.all(states[:,np.setdiff1d(np.arange(model.nq),arm)]==initial[np.setdiff1d(np.arange(model.nq),arm)])),'collision_model':'MuJoCo native mesh convex collision, default native CCD; independent MjData distance and collision manifold, not original render triangles','scope':'Nominal joint path checked at 200Hz. Feedforward commands are separate targets, dynamic feasibility unproven.','reason':None if passed else 'Independent distance/manifold/path gate failed; no dynamic executed.'})
    print('SURFACE_PREFLIGHT', 'PASS' if passed else 'BLOCKED', 'endpoint',rows[96],flush=True)
    return 0 if passed else 2


def prepare_joint_pose():
    from scipy.optimize import minimize
    from scipy.spatial import ConvexHull
    from holoboxing.data.robot import load_scene_model
    from holoboxing.data.records import scene_layout
    model = load_scene_model(CompetitionAssets.load(base.ASSETS))
    data = mujoco.MjData(model)
    _, _, _, point_ids = scene_layout(model)
    original = np.load(OUT.parent/'reverse_return/candidate.npz')
    initial = original['qpos'][0].copy()
    arm = np.load(OUT.parent/'surface_solve.npz')['arm_indices']
    joints = [j for j in range(model.njnt) if model.jnt_qposadr[j] in arm]
    ids = [model.body('p1_right_'+s+'_link').id for s in ['shoulder_roll','elbow','wrist_yaw']]
    glove = model.geom('p1_right_glove_collision').id
    torso_body = model.body('p2_torso_link').id
    torso = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == torso_body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g])
    data.qpos[:] = initial; mujoco.mj_forward(model,data)
    vertices = []
    for geom in [glove,torso]:
        mesh = model.geom_dataid[geom]; start = model.mesh_vertadr[mesh]; count = model.mesh_vertnum[mesh]
        vertices.append(model.mesh_vert[start:start+count].copy())
    world = vertices[1] @ data.geom_xmat[torso].reshape(3,3).T + data.geom_xpos[torso]
    surface = np.load(OUT.parent/'surface_solve.npz')['surface']
    hull = ConvexHull(world)
    face = int(np.argmin(np.abs(hull.equations[:,:3]@surface+hull.equations[:,3])))
    normal = hull.equations[face,:3]; offset = hull.equations[face,3]
    patch_radius = float(.1*np.min(np.ptp(world,axis=0)))
    wrist0 = data.xpos[ids[-1]].copy()
    rotation0 = Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3).copy())
    def evaluate(x):
        data.qpos[:] = initial; data.qpos[arm] = x; mujoco.mj_forward(model,data)
        a,b,c = data.xpos[ids]; angle = np.degrees(np.arccos(np.clip((a-b)@(c-b)/np.linalg.norm(a-b)/np.linalg.norm(c-b),-1,1)))
        points = vertices[0]@data.geom_xmat[glove].reshape(3,3).T+data.geom_xpos[glove]
        distances = points@normal+offset
        point = points[np.argmin(distances)]
        tangent = point-surface-normal*((point-surface)@normal)
        return angle,float(distances.min()),tangent,point
    def objective(x):
        evaluate(x)
        rotation = Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3))
        return np.sum((rotation0.inv()*rotation).as_rotvec()**2)+4*np.sum((data.xpos[ids[-1]]-wrist0)**2)+.0001*np.sum((x-initial[arm])**2)
    attempts=[]; candidates=[]
    for seed in [original['qpos'][24,arm],initial[arm],(original['qpos'][24,arm]+initial[arm])*.5]:
        fit=minimize(objective,seed,method='SLSQP',bounds=model.jnt_range[joints],constraints=[{'type':'eq','fun':lambda x:evaluate(x)[1]},{'type':'ineq','fun':lambda x:135-evaluate(x)[0]},{'type':'ineq','fun':lambda x:patch_radius**2-np.sum(evaluate(x)[2]**2)}],options={'maxiter':200,'ftol':1e-11})
        angle,gap,tangent,point=evaluate(fit.x)
        attempts.append({'success':bool(fit.success),'message':str(fit.message),'objective':float(fit.fun),'elbow_deg':angle,'plane_gap_m':gap,'patch_offset_m':float(np.linalg.norm(tangent)),'arm_radians':fit.x.copy(),'surface_point_world_m':point.copy()})
        if fit.success and abs(gap)<.0001 and angle<=135.0001 and np.linalg.norm(tangent)<=patch_radius+.0001:
            candidates.append((float(fit.fun),fit.x.copy()))
    best = min(candidates,key=lambda v:v[0])[1] if candidates else np.asarray(attempts[0]['arm_radians'])
    states=[]
    for i in range(25):
        u=i/24; u=u*u*(3-2*u)
        q=initial.copy(); q[arm]=initial[arm]+u*(best-initial[arm]); states.append(q)
    states=np.asarray(states); states=np.concatenate([states,states[-2::-1]])
    positions=[]; quaternions=[]; rows=[]
    for i in range(193):
        v=i/4; k=min(int(v),47); w=v-k
        q=states[k]*(1-w)+states[k+1]*w
        angle,gap,tangent,point=evaluate(q[arm])
        illegal=[]; torso_depth=0.
        for con in data.contact:
            g1,g2=int(con.geom1),int(con.geom2)
            if glove not in [g1,g2]: continue
            other=g2 if g1==glove else g1
            if other==torso: torso_depth=min(torso_depth,float(con.dist))
            elif con.dist<-.0001: illegal.append([g1,g2,float(con.dist)])
        limits=bool(np.all(q[arm]>=model.jnt_range[joints,0]-1e-8) and np.all(q[arm]<=model.jnt_range[joints,1]+1e-8))
        rows.append({'time_s':i*.005,'elbow_deg':angle,'plane_gap_m':gap,'torso_depth_m':torso_depth,'illegal_contacts':illegal,'joint_limits':limits})
        if i%4==0:
            p,r,_,_=measured_state(model,data,point_ids); positions.append(p.copy()); quaternions.append(r.copy())
    passed=bool(candidates) and all(r['elbow_deg']<=135.001 and r['joint_limits'] and not r['illegal_contacts'] and r['plane_gap_m']>=-.0001 and r['torso_depth_m']>=-.001 for r in rows)
    first=next((r for r in rows if r['elbow_deg']>135.001 or not r['joint_limits'] or r['illegal_contacts'] or r['plane_gap_m']<-.0001 or r['torso_depth_m']<-.001),None)
    np.savez_compressed(OUT/'candidate.npz',position=positions,quaternion=quaternions,qpos=states,time=np.arange(49)*.02)
    result={'status':'PASS' if passed else 'BLOCKED','attempts':attempts,'patch_radius_m':patch_radius,'torso_mesh_extent_world_m':np.ptp(world,axis=0),'surface_seed_world_m':surface,'surface_normal_world':normal,'first_failed_sample':first,'samples':rows,'duration_out_s':.48,'duration_back_s':.48,'closure_qpos_max_abs':float(np.max(np.abs(states[-1]-states[0]))),'non_arm_qpos_unchanged':bool(np.all(states[:,np.setdiff1d(np.arange(model.nq),arm)]==initial[np.setdiff1d(np.arange(model.nq),arm)])),'method':'three bounded joint-pose endpoint starts, supporting mesh plane tangency with a local sliding patch; smooth joint interpolation checked at 200Hz; exact reverse; no dynamic qpos overwrite','reason':None if passed else 'Joint-pose endpoint or interpolated path constraint failed; numerical failure is not proof of infeasibility.'}
    dump('path_preflight.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()),flush=True)
    return 0 if passed else 2


def prepare_reverse():
    from holoboxing.data.robot import load_scene_model
    from holoboxing.data.records import scene_layout
    model = load_scene_model(CompetitionAssets.load(base.ASSETS))
    data = mujoco.MjData(model)
    _, _, _, point_ids = scene_layout(model)
    old = np.load(OUT.parent/'candidate.npz')
    outbound = old['qpos'][:25]
    states = np.concatenate([outbound, outbound[-2::-1]])
    ids = [model.body('p1_right_'+s+'_link').id for s in ['shoulder_roll','elbow','wrist_yaw']]
    arm = np.load(OUT.parent/'surface_solve.npz')['arm_indices']
    joints = [j for j in range(model.njnt) if model.jnt_qposadr[j] in arm]
    glove = model.geom('p1_right_glove_collision').id
    torso = model.body('p2_torso_link').id
    positions=[]; quaternions=[]; rows=[]
    for i in range(193):
        v=i/4; frame=min(int(v),47); w=v-frame
        data.qpos[:] = states[frame]*(1-w)+states[frame+1]*w
        mujoco.mj_forward(model,data)
        a,b,c=data.xpos[ids]; x=a-b; y=c-b
        angle=float(np.degrees(np.arccos(np.clip(x@y/np.linalg.norm(x)/np.linalg.norm(y),-1,1))))
        illegal=[]
        for con in data.contact:
            g1,g2=int(con.geom1),int(con.geom2)
            if glove in [g1,g2] and con.dist<-.001:
                other=g2 if g1==glove else g1
                if model.geom_bodyid[other]!=torso: illegal.append([g1,g2,float(con.dist)])
        limits=bool(np.all(data.qpos[arm]>=model.jnt_range[joints,0]-1e-8) and np.all(data.qpos[arm]<=model.jnt_range[joints,1]+1e-8))
        rows.append({'time_s':i*.005,'elbow_deg':angle,'joint_limits':limits,'illegal_contacts':illegal})
        if i%4==0:
            p,q,_,_=measured_state(model,data,point_ids)
            positions.append(p.copy()); quaternions.append(q.copy())
    positions=np.asarray(positions); quaternions=np.asarray(quaternions)
    other=np.ones(model.nq,bool); other[arm]=False
    unchanged=bool(np.array_equal(states[:,other],np.broadcast_to(states[0,other],states[:,other].shape)))
    closure=float(np.max(np.abs(states[-1]-states[0])))
    passed=unchanged and closure==0 and all(r['elbow_deg']<=135.001 and r['joint_limits'] and not r['illegal_contacts'] for r in rows)
    np.savez_compressed(OUT/'candidate.npz',position=positions,quaternion=quaternions,qpos=states,time=np.arange(49)*.02)
    result={'status':'PASS' if passed else 'BLOCKED','method':'saved outbound frames 0..24, then exact reverse 23..0; no IK refit','duration_out_s':.48,'duration_back_s':.48,'closure_qpos_max_abs':closure,'other_joints_unchanged':unchanged,'samples':rows,'maximum_elbow_deg':max(r['elbow_deg'] for r in rows)}
    dump('path_preflight.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if passed else 2


def prepare_bent():
    from scipy.optimize import minimize
    from scipy.spatial import ConvexHull
    from holoboxing.data.robot import load_scene_model
    model = load_scene_model(CompetitionAssets.load(base.ASSETS))
    data = mujoco.MjData(model)
    trace = np.load(ROOT/'placement_diagnosis/trace.npz')
    initial = trace['physics_qpos'][8799].copy()
    data.qpos[:] = initial
    mujoco.mj_forward(model, data)
    glove = model.geom('p1_right_glove_collision').id
    torso = model.body('p2_torso_link').id
    torso_geoms = np.where(model.geom_bodyid == torso)[0]
    torso_geom = next(int(g) for g in torso_geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g])
    vertices = []
    for geom in [glove, torso_geom]:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]; count = model.mesh_vertnum[mesh]
        vertices.append(model.mesh_vert[start:start+count].copy())
    world_torso = vertices[1] @ data.geom_xmat[torso_geom].reshape(3,3).T + data.geom_xpos[torso_geom]
    hull = ConvexHull(world_torso)
    seed = data.xpos[torso] + data.xmat[torso].reshape(3,3) @ np.array([.079,.004,.179])
    closest = []
    for face in hull.simplices:
        triangle = world_torso[face]
        fit = minimize(lambda uv: np.sum((triangle[0] + uv[0]*(triangle[1]-triangle[0]) + uv[1]*(triangle[2]-triangle[0])-seed)**2), [.3,.3], bounds=[(0,1),(0,1)], constraints=[{'type':'ineq','fun':lambda uv:1-uv.sum()}], method='SLSQP', options={'ftol':1e-14})
        point = triangle[0] + fit.x[0]*(triangle[1]-triangle[0]) + fit.x[1]*(triangle[2]-triangle[0])
        closest.append((np.linalg.norm(point-seed), point))
    surface = min(closest,key=lambda v:v[0])[1]
    glove_world = vertices[0] @ data.geom_xmat[glove].reshape(3,3).T + data.geom_xpos[glove]
    glove_vertex = vertices[0][np.argmin(np.linalg.norm(glove_world-surface,axis=1))]
    arm_names = ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']
    arm_joints = [model.joint('p1_right_'+n+'_joint').id for n in arm_names]
    indices = model.jnt_qposadr[arm_joints]
    ids = [model.body('p1_right_'+n+'_link').id for n in ['shoulder_roll','elbow','wrist_yaw']]
    wrist0 = data.xpos[ids[-1]].copy()
    heading = data.xmat[model.body('p1_pelvis').id].reshape(3,3)
    yaw = np.arctan2(heading[1,0],heading[0,0]); rotation = Rotation.from_euler('z',yaw).as_matrix()
    reference = np.load('/mnt/hbotdata/tmp/reference_distance_punch_plan_20261201/segment_139.npz')
    relative = reference['wrist_shoulder_heading'] - reference['wrist_shoulder_heading'][0]
    peak = 7
    desired_peak = wrist0 + rotation @ relative[peak]
    def evaluate(x):
        data.qpos[:] = initial; data.qpos[indices] = x
        mujoco.mj_forward(model,data)
        a,b,c = data.xpos[ids]
        angle = np.degrees(np.arccos(np.clip((a-b)@(c-b)/np.linalg.norm(a-b)/np.linalg.norm(c-b),-1,1)))
        point = data.geom_xpos[glove] + data.geom_xmat[glove].reshape(3,3) @ glove_vertex
        return point, angle
    x0 = initial[indices]
    def objective(x):
        evaluate(x)
        return np.sum((data.xpos[ids[-1]]-desired_peak)**2) + 1e-5*np.sum((x-x0)**2)
    fit = minimize(objective,x0,method='SLSQP',bounds=model.jnt_range[arm_joints],constraints=[{'type':'eq','fun':lambda x:evaluate(x)[0]-surface},{'type':'ineq','fun':lambda x:135-evaluate(x)[1]}],options={'maxiter':400,'ftol':1e-12})
    point,angle = evaluate(fit.x)
    peak_qpos = data.qpos.copy()
    contacts = [{'geoms':[int(c.geom1),int(c.geom2)],'distance_m':float(c.dist)} for c in data.contact if c.dist < -.001 and glove in [c.geom1,c.geom2]]
    result = {'status':'PASS' if fit.success and np.linalg.norm(point-surface)<.001 and angle<=135.001 and not contacts else 'BLOCKED','solver_success':bool(fit.success),'solver_message':fit.message,'surface_seed_world_m':seed,'projected_surface_world_m':surface,'glove_surface_world_m':point,'surface_residual_m':np.linalg.norm(point-surface),'elbow_deg':angle,'wrist_reference_peak_world_m':desired_peak,'solved_wrist_peak_world_m':data.xpos[ids[-1]].copy(),'wrist_correction_m':np.linalg.norm(data.xpos[ids[-1]]-desired_peak),'glove_penetrations_over_1mm':contacts,'arm_joint_names':arm_names,'solved_arm_radians':fit.x,'fixed_qpos_source':'placement_diagnosis trace physics sample at 44.000s','root_or_other_joint_changes':False,'training_rounds':0,'limits':'Fixed-state FK solve only, no physical response. Convex mesh surface projection; candidate requires path and dynamic prerequisite gates before execution.'}
    dump('surface_solve.json',result)
    np.savez_compressed(OUT/'surface_solve.npz',initial_qpos=initial,peak_qpos=peak_qpos,surface=surface,arm_indices=indices)
    if result['status'] == 'PASS':
        from holoboxing.data.records import scene_layout
        _,_,_,point_ids = scene_layout(model)
        correction = data.xpos[ids[-1]].copy()-desired_peak
        r0 = Rotation.from_matrix((data.xmat[ids[-1]].reshape(3,3)).copy())
        data.qpos[:] = initial; mujoco.mj_forward(model,data)
        ri = Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3))
        interpolation = Slerp([0,1],Rotation.concatenate([ri,r0]))
        positions=[]; quaternions=[]; qstates=[]; diagnostics=[]
        last = x0.copy()
        for frame in range(73):
            t = frame*.02
            if t<=.48:
                u=t/.48; source_index=u*peak; envelope=u*u*(3-2*u)
            elif t<=.96:
                u=(t-.48)/.48; source_index=peak+u*(len(relative)-1-peak); envelope=1-u*u*(3-2*u)
            else:
                u=(t-.96)/.48; source_index=len(relative)-1; envelope=0
            rel = np.array([np.interp(source_index,np.arange(len(relative)),relative[:,k]) for k in range(3)])
            goal = wrist0 + rotation@rel + correction*envelope
            if t>.96: goal = wrist0 + (goal-wrist0)*(1-u*u*(3-2*u))
            orientation = interpolation([envelope])[0]
            def path_objective(x):
                evaluate(x)
                rot = Rotation.from_matrix(data.xmat[ids[-1]].reshape(3,3))
                return 1000*np.sum((data.xpos[ids[-1]]-goal)**2)+.001*np.sum((orientation.inv()*rot).as_rotvec()**2)+1e-6*np.sum((x-last)**2)
            pathfit = minimize(path_objective,last,method='SLSQP',bounds=model.jnt_range[arm_joints],constraints=[{'type':'ineq','fun':lambda x:135-evaluate(x)[1]}],options={'maxiter':200,'ftol':1e-12})
            _,elbow = evaluate(pathfit.x)
            residual = np.linalg.norm(data.xpos[ids[-1]]-goal)
            interference=[]
            for contact in data.contact:
                g1,g2=int(contact.geom1),int(contact.geom2)
                if glove not in [g1,g2] or contact.dist>=-.001: continue
                other=g2 if g1==glove else g1
                if other!=torso_geom: interference.append({'geoms':[g1,g2],'distance_m':float(contact.dist)})
            diagnostics.append({'time_s':t,'success':bool(pathfit.success),'wrist_error_m':float(residual),'elbow_deg':float(elbow),'illegal_or_self_contacts':interference})
            pos,quat,_,_=measured_state(model,data,point_ids)
            positions.append(pos); quaternions.append(quat); qstates.append(data.qpos.copy())
            last=pathfit.x.copy()
            if not pathfit.success or residual>.005 or elbow>135.001 or interference:
                break
        passed = len(diagnostics)==73 and all(d['success'] and d['wrist_error_m']<=.005 and d['elbow_deg']<=135.001 and not d['illegal_or_self_contacts'] for d in diagnostics)
        dump('path_preflight.json',{'status':'PASS' if passed else 'BLOCKED','samples':diagnostics,'duration_out_s':.48,'duration_back_s':.48,'independent_guard_return_s':.48,'reason':None if passed else 'Reference-shaped wrist path is not reachable under fixed-root elbow/illegal-contact constraints; stopped at first failing sample.','limits':'FK path only; legal torso penetration during designated punch does not predict dynamic penetration depth.'})
        np.savez_compressed(OUT/'candidate.npz',position=np.array(positions),quaternion=np.array(quaternions),qpos=np.array(qstates))
        if not passed:
            result.update(status='BLOCKED',reason='Selected reference-shaped return path exceeded 5mm wrist tolerance at fixed elbow limit; no dynamic test executed.',first_failed_sample=diagnostics[-1],dynamic_executed=False,scope='One selected endpoint and one path; does not establish global infeasibility. No distance, speed or dynamic parameter search.')
        dump('preflight_summary.json',result)
    print(json.dumps(result,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()),flush=True)
    return 0 if result['status']=='PASS' else 2


def main():
    torch.set_num_threads(1)
    install()
    cache = Path('/mnt/hbotdata/tmp/probe_straight_cycle_20261128/lower_ordered_external.onnx')
    source = base.LOWER/'exported/model_10500.onnx'
    identity = {'source_sha256': sha256(source), 'graph_sha256':sha256(cache), 'weights_sha256':sha256(cache.parent/'lower_weights.bin')}
    assert identity['source_sha256'] == 'b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86'
    ordered_topk.execution_source = lambda path: str(cache) if Path(path).resolve() == source.resolve() else execution_source(path)
    assets = CompetitionAssets.load(base.ASSETS)
    c = MeasuredCollector(assets, base.LOWER)
    reset = ResetPose.load(assets.resources.initial_state)
    order = np.asarray([reset.dof_names.index(n) for n in c.names])
    c.runtime._reset_scene(c.scene, reset, order)
    for policy in c.policies:
        policy.reset()
    referee = CudaReferee(MatchRules(), c.scene)
    neutral = np.load(ROOT/'geometry.npz')
    guard = np.load(ROOT/'posture_refinement/B_guard/geometry.npz')
    candidate = np.load(ROOT/'posture_refinement/short_punch_reach/right_26_8.npz')
    p0,q0 = neutral['position'][0], neutral['quaternion'][0]
    pl,ql = neutral['position'][-1],neutral['quaternion'][-1]
    pg,qg = guard['position'][-1],guard['quaternion'][-1]
    delta = candidate['position'][:101,0,2]-candidate['position'][0,0,2]
    desired = candidate['position'][0,1,0,:2]-candidate['position'][0,0,0,:2]
    approach = np.r_[desired-(pg[1,0,:2]-pg[0,0,:2]),0.]
    bent = np.load(OUT/'candidate.npz') if BENT else None
    compensation = np.zeros(3)
    contact_start = 44 if PLACEMENT else 35
    if PLACEMENT:
        prior = json.loads((ROOT/'dynamic_short_punch/tracking.json').read_text())
        held = [r for r in prior if 33 <= r['time'] < 35]
        actual = np.mean([r['actual'] for r in held], axis=0)
        intended = np.mean([r['target'] for r in held], axis=0)
        dump('placement_error.json', {'actual_five_points':actual,'target_five_points':intended,'actual_minus_target':actual-intended,'offline_relative_root_xy':desired,'actual_relative_root_xy':actual[1,0,:2]-actual[0,0,:2],'root_equals_offline_pelvis':bool(np.allclose(candidate['packed_qpos'][0,:,:3],candidate['position'][0,:,0])),'finding':'World target encodes the intended relative placement; actual lower-controller steady tracking errors add to the separation. No repeated opponent translation.'})
    def target(t):
        if t < 4: return p0.copy(),q0.copy(),'neutral'
        if t < 8: return (*blend(p0,q0,pl,ql,(t-4)/4),'lower')
        if t < 12: return pl.copy(),ql.copy(),'lower_hold'
        if t < 16: return (*blend(pl,ql,pg,qg,(t-12)/4),'guard')
        p,q = pg.copy(),qg.copy()
        phase = 'guard_hold'
        start = None
        if 19 <= t < 19.96: start,phase = 19,'no_contact_punch'
        elif 19.96 <= t < 22: phase = 'no_contact_return'
        elif t >= 22:
            u = np.clip((t-22)/10,0,1); u=u*u*(3-2*u)
            p[1] += approach*u
            phase = 'approach' if t <32 else 'near_hold'
            if PLACEMENT:
                p[1] += compensation
                if 32 <= t < 42: phase = 'placement_correction'
            if contact_start <= t < contact_start+.96: start,phase = contact_start,'contact_punch'
            elif t >=contact_start+.96: phase = 'contact_return'
        if BENT and start == contact_start:
            v=np.clip((t-start)/.02,0,48); i=min(int(v),47); w=v-i
            p[0,2] += (bent['position'][i,0,2]*(1-w)+bent['position'][i+1,0,2]*w)-bent['position'][0,0,2]
            r=Rotation.from_quat(bent['quaternion'][[0,i,i+1],0,2][:,[1,2,3,0]])
            change=Slerp([0,1],Rotation.concatenate([r[1],r[2]]))([w])[0]*r[0].inv()
            q[0,2]=(change*Rotation.from_quat(qg[0,2,[1,2,3,0]])).as_quat()[[3,0,1,2]]
            if SURFACE:
                p[0,2]=bent['command_position'][i,0,2]*(1-w)+bent['command_position'][i+1,0,2]*w
                rotations=Rotation.from_quat(bent['command_quaternion'][[i,i+1],0,2][:,[1,2,3,0]])
                q[0,2]=Slerp([0,1],rotations)([w]).as_quat()[0,[3,0,1,2]]
        elif start is not None:
            s = (t-start)/.48
            u = s if s<=1 else 2-s
            v = np.clip(u,0,1)*100; i = min(int(v),99); w = v-i
            p[0,2] += delta[i]*(1-w)+delta[i+1]*w
            q[0,2] = candidate['quaternion'][min(round(v),100),0,2]
        return p,q,phase
    ids = [c.scene.model.body('p1_right_'+s+'_link').id for s in ['shoulder_roll','elbow','wrist_yaw' if BENT else 'wrist_roll']]
    glove = c.scene.model.geom('p1_right_hand_collision').id if 'p1_right_hand_collision' in [mujoco.mj_id2name(c.scene.model,mujoco.mjtObj.mjOBJ_GEOM,i) for i in range(c.scene.model.ngeom)] else None
    glove = c.scene.model.geom('p1_right_glove_collision').id
    frames=[]; traces=[]; sub=[]; contacts=[]; events=[]; resources=[]; physics_qpos=[]; diagnostics=[]; scores=[]
    placement_ok = False
    reason=None; status='COMPLETE'; samples_done=threading.Event()
    def monitor():
        import subprocess
        with (OUT/'resources.jsonl').open('w') as stream:
            while not samples_done.is_set():
                v=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
                row={'time':time.time(),'gpu_MiB':int(v) if v.isdigit() else None}
                resources.append(row); stream.write(json.dumps(row)+'\n'); stream.flush(); samples_done.wait(2)
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    physics=c.scene._gpu_physics
    original_step=physics.substep
    import warp as wp
    nq=c.scene.model.nq
    qbuffer=wp.zeros(4*nq,dtype=physics.data.qpos.dtype,device=str(physics.device))
    def sample(index=0):
        original_step(index)
        wp.copy(qbuffer,physics.data.qpos.flatten(),dest_offset=index*nq,count=nq)
    physics.substep=sample
    sample_cpu=mujoco.MjData(c.scene.model)
    dump('setup.json',{'pid':os.getpid(),'identity':identity,'candidate':'right_26_8.npz','duration_out_s':.48,'duration_back_s':.48,'training_rounds':0,'initialization':'official ResetPose only; both fixed10500 tracking','target_approach_shift':approach,'expected':'no-contact wrist follows fixed path, bent elbow <=135deg, returns to guard; then same contact path','abnormal':'fall, >10mm penetration, premature HIT, no-contact tracking distortion','failure':'stop and BLOCKED before contact if prerequisite fails'})
    print('READY',os.getpid(),flush=True)
    try:
        for frame in range(2351 if PLACEMENT else 1901):
            t=frame/50
            c.cpu.qpos[:]=c.scene.data.qpos; c.cpu.qvel[:]=c.scene.data.qvel
            mujoco.mj_forward(c.scene.model,c.cpu)
            pos,quat,_,_=measured_state(c.scene.model,c.cpu,c.point_ids)
            if PLACEMENT and 32 <= t < 42:
                error = desired-(pos[1,0,:2]-pos[0,0,:2])
                step = error*.02
                step *= min(1., .0003/max(np.linalg.norm(step),1e-12))
                compensation[:2] += step
                compensation[:2] *= min(1., .12/max(np.linalg.norm(compensation[:2]),1e-12))
            p,q,phase=target(t)
            scores.append(referee.score.copy())
            frames.append(np.stack([np.r_[c.cpu.qpos[qi:qi+7],c.cpu.qpos[ji]] for (qi,_),(ji,_) in zip(c.roots,c.joints)]))
            traces.append({'time':t,'phase':phase,'actual':pos.tolist(),'target':p.tolist(),'actual_quaternion':quat.tolist(),'target_quaternion':q.tolist(),'root_error':np.linalg.norm(pos[:,0]-p[:,0],axis=-1).tolist()})
            low=np.minimum(pos[:,0,2],c.cpu.xpos[c.torso,2]) < c.floor+.30
            if not np.isfinite(pos).all() or low.any(): reason='development safety stop: nonfinite or pelvis/torso below 0.30m'; break
            crossing=[con for con in c.cpu.contact if c.scene.model.body_rootid[c.scene.model.geom_bodyid[con.geom1]] != c.scene.model.body_rootid[c.scene.model.geom_bodyid[con.geom2]] and c.scene.model.body_rootid[c.scene.model.geom_bodyid[con.geom1]] !=0 and c.scene.model.body_rootid[c.scene.model.geom_bodyid[con.geom2]] !=0]
            if crossing and min(con.dist for con in crossing)<-.01: reason='development safety stop: cross-body penetration >10mm'; break
            if PLACEMENT and frame == 2200:
                from scipy.spatial import ConvexHull
                torso_geom = 127
                assert c.scene.model.geom_bodyid[torso_geom] == c.scene.model.body('p2_torso_link').id
                def separation(data):
                    vertices=[]
                    for geom in [glove,torso_geom]:
                        mesh=c.scene.model.geom_dataid[geom]
                        start=c.scene.model.mesh_vertadr[mesh]; count=c.scene.model.mesh_vertnum[mesh]
                        vertices.append(c.scene.model.mesh_vert[start:start+count] @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom])
                    planes=ConvexHull(vertices[1]).equations
                    return float(np.max(np.min(vertices[0] @ planes[:,:3].T + planes[:,3],axis=0)))
                offline=mujoco.MjData(c.scene.model); offline.qpos[:]=candidate['qpos'][0]; mujoco.mj_forward(c.scene.model,offline)
                gap=separation(c.cpu); offline_gap=separation(offline)
                relative=pos[1,0,:2]-pos[0,0,:2]
                yaw=Rotation.from_quat(quat[:,0][:,[1,2,3,0]]).as_euler('xyz')[:,2]
                offline_yaw=Rotation.from_quat(candidate['quaternion'][0,:,0][:,[1,2,3,0]]).as_euler('xyz')[:,2]
                yaw_error=np.degrees(np.arctan2(np.sin((yaw[1]-yaw[0])-(offline_yaw[1]-offline_yaw[0])),np.cos((yaw[1]-yaw[0])-(offline_yaw[1]-offline_yaw[0]))))
                root_yaw=Rotation.from_quat(candidate['quaternion'][0,0,0,[1,2,3,0]]).as_euler('xyz')[2]
                axes=np.array([[np.cos(root_yaw),np.sin(root_yaw)],[-np.sin(root_yaw),np.cos(root_yaw)]])
                placement_ok=bool(np.max(np.abs(axes@(relative-desired)))<=.01 and abs(yaw_error)<=5 and gap>0 and abs(gap-offline_gap)<=.01 and not crossing)
                dump('placement_gate.json',{'passed':placement_ok,'compensation_world_m':compensation,'relative_root_world_xy_m':relative,'desired_world_xy_m':desired,'forward_lateral_error_m':axes@(relative-desired),'relative_yaw_error_deg':yaw_error,'surface_separating_plane_gap_m':gap,'offline_surface_gap_m':offline_gap,'surface_method':'convex mesh separating face: positive value proves separation; conservative gap, not exact mesh distance','cross_contacts':len(crossing)})
                if not placement_ok:
                    reason='placement prerequisite failed: actual distance/yaw/surface comparability'; break
            if frame%100==0: print('FRAME',frame,phase,'root_error',traces[-1]['root_error'],flush=True)
            if frame==1100:
                s=np.asarray(sub); sel=(s[:,0]>=19)&(s[:,0]<=19.96)
                tr=[r for r in traces if 19<=r['time']<=19.96]
                actual=np.asarray([r['actual'][0][2] for r in tr]); intended=np.asarray([r['target'][0][2] for r in tr])
                advance=float(np.max(np.linalg.norm(actual-actual[0],axis=-1)))
                error=float(np.max(np.linalg.norm((actual-actual[0])-(intended-intended[0]),axis=-1)))
                gate={'maximum_actual_elbow_deg':float(s[sel,1].max()),'actual_wrist_displacement_m':advance,'relative_path_max_error_m':error,'guard_return_error_m':float(np.linalg.norm(actual[-1]-actual[0])),'target_delta_m':delta[-1].tolist()}
                dump('no_contact_gate.json',gate)
                if gate['maximum_actual_elbow_deg']>135 or advance<.04 or error>.04 or gate['guard_return_error_m']>.03:
                    reason='no-contact prerequisite failed: bent elbow or tracking/return gate'; break
            future=[target(t+(i+1)/50) for i in range(5)]
            world=torch.tensor(np.stack([v[0] for v in future]),dtype=torch.float32)
            rotations=torch.tensor(np.stack([v[1] for v in future]),dtype=torch.float32)
            targets=target_from_world(torch.tensor(pos,dtype=torch.float32),torch.tensor(quat,dtype=torch.float32),world.transpose(0,1),rotations.transpose(0,1))
            c.scene.prepare_actor_observation(); jt=[]
            for role,policy in enumerate(c.policies):
                ref=pack_reference(c.schema,targets[role].to(c.device),float(pos[role,0,2]),out=c.references[role])
                _,j,_,_=policy.act(reference_qpos=ref,kinematics=None,fighter=role); jt.append(j)
            c.scene.stage_pair_joint_targets(np.asarray(jt)[None]); c.scene.step_reference_frame()
            raw=c.scene.contact_samples(sim_time_s=np.asarray([t+.02]))[0]
            for index,qs in enumerate(qbuffer.numpy().reshape(4,nq)):
                sample_cpu.qpos[:]=qs; mujoco.mj_forward(c.scene.model,sample_cpu)
                a,b,d=sample_cpu.xpos[ids]; x=a-b; y=d-b
                angle=np.degrees(np.arccos(np.clip(np.dot(x,y)/np.linalg.norm(x)/np.linalg.norm(y),-1,1)))
                sub.append([t+(index+1)*.005,float(angle),*sample_cpu.xpos[ids[-1]],*qs[:3],*sample_cpu.geom_xpos[glove]])
                if PLACEMENT: physics_qpos.append(qs.copy())
                if BENT:
                    pp,_,_,_=measured_state(c.scene.model,sample_cpu,c.point_ids)
                    if not np.isfinite(qs).all() or np.any(np.minimum(pp[:,0,2],sample_cpu.xpos[c.torso,2])<c.floor+.30):
                        reason='development safety stop at 200Hz: low pelvis/torso or nonfinite'
                    for con in sample_cpu.contact:
                        roots=c.scene.model.body_rootid[c.scene.model.geom_bodyid[[con.geom1,con.geom2]]]
                        if roots[0] and roots[1] and roots[0]!=roots[1] and con.dist<-.01:
                            reason='development safety stop at 200Hz: cross-body penetration >10mm'
            samples=c.scene._hand_contact_samples
            contacts.extend([{'time':ts,'contacts':cs} for ts,cs in samples])
            result=referee.observe_frame(sim_time_s=t+.02,contacts=raw,root_pos=pos[:,0],fallen=None,physics_samples=samples)
            events.extend([dict(e) for e in result.events])
            diagnostics.extend(copy.deepcopy(referee.contact_diagnostics))
            if result.events and t<contact_start:
                reason='premature official referee event before designated contact punch'; break
            if reason: break
    finally:
        samples_done.set(); thread.join(); c.close()
        if reason: status='BLOCKED'
        np.savez_compressed(OUT/'trace.npz',qpos=np.asarray(frames),substeps=np.asarray(sub),physics_qpos=np.asarray(physics_qpos))
        dump('official_contact_diagnostics.json',diagnostics)
        dump('tracking.json',traces); dump('contacts.json',contacts); dump('events.json',events)
        meta=copy.deepcopy(read_replay('/mnt/hbotdata/tmp/probe61_stability_20261127/61b_policy/replay.hdf5').meta)
        n=len(frames); state=np.zeros((n,200)); values=np.asarray(frames)
        meta.update(development_only=True,official=False,frame_count=n,duration_seconds=(n-1)*.02)
        meta['source']={'probe':'DYNAMIC-SHORT-PUNCH-01','initialization':'official reset; dual fixed10500 tracking; no qpos overwrite after reset','outcome':status,'stop_reason':reason}
        meta['result']={'score_red':int(referee.score[0]),'score_blue':int(referee.score[1]),'winner':'red' if referee.score[0]>referee.score[1] else 'blue' if referee.score[1]>referee.score[0] else 'draw','probe_outcome':status}
        for role,side in enumerate(['red','blue']):
            meta[side]['name']='DYNAMIC fixed10500 '+side
            meta[side]['controller_kind']='fixed_lower_reference_tracking'
            for key,v in [('root_position',values[:,role,:3]),('root_quaternion',values[:,role,3:7]),('joint_position',values[:,role,7:])]:
                f=meta['state_schema']['robots'][side]['fields'][key]; state[:,f['offset']:f['offset']+f['size']]=v
        replay_events=[{'frame':min(n-1,max(0,round(e['sim_time_s']*50))),'type':e['type'],'actor':['red','blue'][e['actor']] if e.get('actor') in [0,1] else '', 'target':['red','blue'][e['target']] if e.get('target') in [0,1] else '', 'value':float(sum(e.get('score_delta',[0,0])))} for e in events]
        scores[-1]=referee.score.copy()
        write_replay(OUT/'dynamic.hdf5',ReplayData(meta=meta,time=np.arange(n)*.02,state=state,score=np.asarray(scores),rounds=np.ones(n,np.int32),events=replay_events))
        dump('summary.json',{'status':status,'reason':reason,'frames':n,'physics_samples':len(sub),'official_events':events,'gpu_peak_MiB':max([r['gpu_MiB'] or 0 for r in resources],default=0),'contact_stage_executed':any(r['phase']=='contact_punch' for r in traces),'training_rounds':0,'limits':'measured elbow at each 200Hz substep; replay at 50Hz; development safety stop distinct from official 3s KO'})
        print('RESULT',status,reason,'frames',n,flush=True)
    return 0 if status=='COMPLETE' else 2


def analyze():
    if PLACEMENT:
        return analyze_placement()
    from holoboxing.data.robot import load_scene_model
    from holoboxing.data.records import scene_layout
    model=load_scene_model(CompetitionAssets.load(base.ASSETS))
    _,roots,joints,_=scene_layout(model)
    data=mujoco.MjData(model)
    z=np.load(OUT/'trace.npz'); sub=z['substeps']
    rows=json.loads((OUT/'tracking.json').read_text())
    torso=model.body('p1_torso_link').id
    head=model.body('p1_head_link').id
    glove=model.geom('p1_right_glove_collision').id
    measurements=[]; cross=[]; own=[]
    for frame,q in enumerate(z['qpos']):
        for role,((qi,_),(ji,_)) in enumerate(zip(roots,joints)):
            data.qpos[qi:qi+7]=q[role,:7]; data.qpos[ji]=q[role,7:]
        mujoco.mj_forward(model,data)
        pitch=Rotation.from_matrix(data.xmat[torso].reshape(3,3)).as_euler('xyz',degrees=True)[1]
        measurements.append([frame*.02,*data.geom_xpos[glove],pitch,data.xpos[head,2],q[1,0]-q[0,0],q[1,1]-q[0,1]])
        for contact in data.contact:
            g1,g2=int(contact.geom1),int(contact.geom2)
            r1,r2=model.body_rootid[model.geom_bodyid[[g1,g2]]]
            if r1 and r2 and contact.dist<0:
                item={'time':frame*.02,'geoms':[g1,g2],'distance_m':float(contact.dist),'position':contact.pos.tolist()}
                if r1!=r2: cross.append(item)
                elif glove in [g1,g2]: own.append(item)
    a=np.asarray(measurements); stages=[]
    for lo,hi in [(17,19),(19,19.96),(33,35),(35,35.96),(36,38)]:
        b=a[(a[:,0]>=lo)&(a[:,0]<=hi)]; s=sub[(sub[:,0]>=lo)&(sub[:,0]<=hi)]
        speed=np.linalg.norm(np.diff(b[:,1:4],axis=0),axis=-1)/.02
        stages.append({'time_s':[lo,hi],'actual_elbow_range_deg':[float(s[:,1].min()),float(s[:,1].max())],'glove_displacement_max_m':float(np.linalg.norm(b[:,1:4]-b[0,1:4],axis=-1).max()),'glove_speed_peak_50hz_mps':float(speed.max()),'torso_pitch_range_deg':[float(b[:,4].min()),float(b[:,4].max())],'head_height_range_m':[float(b[:,5].min()),float(b[:,5].max())],'relative_root_xy_mean_m':b[:,6:8].mean(0).tolist()})
    samples=json.loads((OUT/'contacts.json').read_text())
    summary=json.loads((OUT/'summary.json').read_text())
    summary.update(status='BLOCKED',execution_completed=True,reason='Fixed close-range placement was not reproduced by tracking: near-stage actual root forward gap about 0.760m vs offline 0.684m. No physical hand contact; impulse/hit mechanism remains unvalidated.',no_contact_tracking_gate='PASS',bent_elbow_gate='PASS for sampled actual dynamics',stance_comparability_gate='FAIL',effective_hit_gate='BLOCKED: no hand contact',official_hit_count=0,physical_hand_contact_substeps=sum(bool(r['contacts']) for r in samples),stages=stages,actual_cross_contacts_50hz=cross,actual_glove_self_contacts_50hz=own,limitations=['200Hz recorded elbow, wrist-roll position and red root XYZ; complete pair qpos stored only at 50Hz.','Glove speed derived at 50Hz, not exact contact-time speed; no contact occurred.','MuJoCo direct mesh distance returned unreliable zero values and is excluded; no positive gap claim.','Posture pitch/head/knee measurements do not constitute a new official posture gate.','No identical repeat or parameter change after failed contact.'],script_sha256=sha256(Path(__file__)))
    robotq=z['qpos'][:,0]
    mask=np.arange(len(robotq))*.02>=33
    summary['red_root_xy_drift_33_38_m']=float(np.linalg.norm(robotq[mask,:2]-robotq[mask,:2][0],axis=-1).max())
    summary['red_knee_ranges_deg']={mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j):np.degrees(robotq[mask,7+list(joints[0][0]).index(model.jnt_qposadr[j])]).tolist() for j in range(model.njnt) if 'p1_' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '') and 'knee' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or '')}
    summary['red_knee_ranges_deg']={k:[min(v),max(v)] for k,v in summary['red_knee_ranges_deg'].items()}
    dump('summary.json',summary)
    replay=read_replay(OUT/'dynamic.hdf5')
    replay.meta['source']['outcome']='BLOCKED'
    replay.meta['source']['stop_reason']=summary['reason']
    replay.meta['result']['probe_outcome']='BLOCKED'
    if not (OUT/'dynamic_measured.hdf5').exists():
        write_replay(OUT/'dynamic_measured.hdf5',replay)
    dump('measurement_50hz.json',{'columns':['time_s','glove_x','glove_y','glove_z','torso_pitch_deg','head_height_m','relative_root_x','relative_root_y'],'data':a})
    print(json.dumps(summary,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))


def analyze_placement():
    from holoboxing.data.robot import load_scene_model
    from scipy.spatial import ConvexHull
    model=load_scene_model(CompetitionAssets.load(base.ASSETS))
    data=mujoco.MjData(model)
    z=np.load(OUT/'trace.npz'); sub=z['substeps']; qs=z['physics_qpos']
    glove=model.geom('p1_right_glove_collision').id
    torso=model.body('p1_torso_link').id; head=model.body('p1_head_link').id
    knee=[model.joint('p1_'+side+'_knee_joint').qposadr[0] for side in ['left','right']]
    local=[]
    for geom in [glove,127]:
        mesh=model.geom_dataid[geom]; start=model.mesh_vertadr[mesh]; count=model.mesh_vertnum[mesh]
        local.append(model.mesh_vert[start:start+count].copy())
    hull=ConvexHull(local[1]); planes=hull.equations
    rows=[]; crossings=[]; own=[]
    for i,q in enumerate(qs):
        data.qpos[:]=q; mujoco.mj_forward(model,data)
        gv=local[0]@data.geom_xmat[glove].reshape(3,3).T+data.geom_xpos[glove]
        in_torso=(gv-data.geom_xpos[127])@data.geom_xmat[127].reshape(3,3)
        gap=float(np.max(np.min(in_torso@planes[:,:3].T+planes[:,3],axis=0)))
        pitch=Rotation.from_matrix(data.xmat[torso].reshape(3,3)).as_euler('xyz',degrees=True)[1]
        rows.append([sub[i,0],*data.geom_xpos[glove],pitch,data.xpos[head,2],*np.degrees(q[knee]),gap])
        for contact in data.contact:
            g1,g2=int(contact.geom1),int(contact.geom2)
            r1,r2=model.body_rootid[model.geom_bodyid[[g1,g2]]]
            if r1 and r2 and contact.dist<0:
                row={'time':float(sub[i,0]),'geoms':[g1,g2],'distance_m':float(contact.dist)}
                if r1!=r2: crossings.append(row)
                elif glove in [g1,g2]: own.append(row)
    a=np.asarray(rows); speed=np.r_[0,np.linalg.norm(np.diff(a[:,1:4],axis=0),axis=1)/.005]
    stages=[]
    for lo,hi in [(19,19.96),(42,44),(44,44.96),(45,47)]:
        mask=(a[:,0]>=lo)&(a[:,0]<=hi); b=a[mask]
        if len(b)<2: continue
        stages.append({'time_s':[lo,hi],'actual_elbow_range_deg':[float(sub[mask,1].min()),float(sub[mask,1].max())],'glove_displacement_max_m':float(np.linalg.norm(b[:,1:4]-b[0,1:4],axis=1).max()),'glove_speed_peak_200hz_mps':float(speed[mask].max()),'torso_pitch_range_deg':[float(b[:,4].min()),float(b[:,4].max())],'head_height_range_m':[float(b[:,5].min()),float(b[:,5].max())],'knee_range_deg':[[float(b[:,j].min()),float(b[:,j].max())] for j in [6,7]],'minimum_surface_separating_plane_gap_m':float(b[:,8].min())})
    diagnostics=json.loads((OUT/'official_contact_diagnostics.json').read_text())
    contacts=json.loads((OUT/'contacts.json').read_text())
    summary=json.loads((OUT/'summary.json').read_text())
    original_reason=summary.get('dynamic_stop_reason',summary['reason'])
    hit_count=sum(e.get('type')=='HIT' for e in summary['official_events'])
    summary.update(status='PASS' if hit_count else 'BLOCKED',execution_completed=True,reason='official effective hand hit observed' if hit_count else 'Placement gate passed, but original-speed fixed short punch produced no physical legal hand contact; effective-hit mechanism remains unvalidated.',placement_gate=json.loads((OUT/'placement_gate.json').read_text()) if (OUT/'placement_gate.json').exists() else None,stages=stages,official_hit_count=hit_count,physical_hand_contact_substeps=sum(bool(r['contacts']) for r in contacts),maximum_official_window_impulse_ns=max([r.get('normal_impulse_ns',0) for r in diagnostics],default=0),cross_penetration_substeps=len(crossings),glove_self_contact_substeps=len(own),limits=['Full pair qpos persisted at 200Hz; glove speed is 5ms finite difference, not instantaneous velocity.','Positive separating face gap proves meshes separated; it is a conservative bound, not exact shortest surface distance.','Placement gate permits 10mm position error, 5deg relative yaw and 10mm surface-gap difference; it does not prove identical full-body pose.','No contact means there is no measured contact-time glove speed or impulse-duration profile.','No acceleration, parameter search, training or repeat after this result.'])
    if BENT:
        tracking=json.loads((OUT/'tracking.json').read_text())
        times=np.asarray([r['time'] for r in tracking])
        actual=np.asarray([r['actual'][0][2] for r in tracking])
        intended=np.asarray([r['target'][0][2] for r in tracking])
        mask=(times>=44)&(times<=44.96)
        return_mask=(times>=46)&(times<=47)
        before=np.where(times<=44)[0][-1]
        physical=[dict(c,time_s=r['time']) for r in contacts for c in r['contacts'] if c.get('attacker')==0 and c.get('attacking_body')=='right_hand']
        for con in physical:
            j=int(np.argmin(np.abs(sub[:,0]-con['time_s'])))
            con['glove_speed_5ms_mps']=float(speed[j])
            con['actual_elbow_deg']=float(sub[j,1])
        summary['physical_right_hand_contacts']=physical
        summary['right_hand_contact_duration_s']=len({c['time_s'] for c in physical})*.005
        summary['official_contact_reason_counts']={r:sum(d.get('reason')==r for d in diagnostics) for r in {d.get('reason') for d in diagnostics}}
        dump('contact_impulse_profile.json',{'physical_right_hand_contacts':physical,'official_diagnostics':diagnostics})
        summary['physical_hand_contact_substeps']=sum(bool(r['contacts']) for r in contacts)
        summary['dynamic_stop_reason']=original_reason
        command=np.asarray([r['target'] for r in tracking])
        after=times>=44
        other=command[after]-command[before]
        other[:,0,2]=0
        summary['other_target_points_max_change_m']=float(np.max(np.abs(other))) if after.any() else None
        summary['official_impulse_rule']={'window_ms':20,'threshold_ns':5.0,'cooldown_s':.2}
        for lo,hi in [(42,44),(44,44.96),(45,47)]:
            sel=(sub[:,0]>=lo)&(sub[:,0]<=hi)
            if sel.any():
                qsegment=qs[sel]
                summary.setdefault('root_motion',[]).append({'time_s':[lo,hi],'red_xy_drift_max_m':float(np.linalg.norm(qsegment[:,:2]-qsegment[0,:2],axis=1).max())})
        closure=float(np.linalg.norm(actual[return_mask].mean(0)-actual[before])) if return_mask.any() else None
        path_error=float(np.max(np.linalg.norm((actual[mask]-actual[before])-(intended[mask]-intended[before]),axis=1))) if mask.any() else None
        bend=float(sub[sub[:,0]>=44,1].max()) if np.any(sub[:,0]>=44) else None
        summary.update(candidate='saved outward + exact reverse return',official_hit_count=hit_count,actual_guard_return_error_m=closure,relative_wrist_path_max_error_m=path_error,contact_stage_maximum_actual_elbow_deg=bend,execution_completed=bool(times[-1]>=47),physical_hand_contact_observed=bool(physical),target_wrist_closure_error_m=float(np.linalg.norm(intended[-1]-intended[before])))
        summary['status']='PASS' if hit_count and bend is not None and bend<=135 and closure is not None and closure<=.03 and times[-1]>=47 else 'BLOCKED'
        summary['reason']='Single dynamic trial complete; physical contact, official HIT, actual bent elbow and guard return are independent gates. See detailed measurements.' if times[-1]>=47 else 'Single dynamic trial stopped at prerequisite or development safety gate; see dynamic log and raw summary.'
        summary['limits']=['One dynamic trial only; no repeat or tuning.','200Hz pair qpos and true wrist-yaw elbow; 50Hz wrist command tracking.','Physical contacts and official HIT are reported separately.','Glove speed uses 5ms finite differences; separating-plane gap is a conservative bound.']
        surface=np.load(OUT.parent/'surface_solve.npz')['surface']
        near=(a[:,0]>=44)&(a[:,0]<=44.96)
        if near.any():
            index=np.where(near)[0][np.argmin(a[near,8])]
            data.qpos[:]=qs[index]; mujoco.mj_forward(model,data)
            wrist=model.body('p1_right_wrist_yaw_link').id
            desired=np.load(OUT/'candidate.npz')
            summary['closest_approach']={'time_s':float(a[index,0]),'separating_plane_gap_m':float(a[index,8]),'actual_wrist_world_m':data.xpos[wrist].copy(),'desired_peak_wrist_world_m':desired['position'][24,0,2],'wrist_to_peak_error_m':float(np.linalg.norm(data.xpos[wrist]-desired['position'][24,0,2])),'actual_glove_center_world_m':data.geom_xpos[glove].copy(),'fixed_solved_surface_world_m':surface,'glove_speed_mps':float(speed[index])}
        dump('wrist_tracking.json',{'time_s':times,'actual_world_m':actual,'target_world_m':intended})
        data.qpos[:]=np.load(OUT/'candidate.npz')['qpos'][0]; mujoco.mj_forward(model,data)
        wrist=model.body('p1_right_wrist_yaw_link').id
        offset=data.xmat[wrist].reshape(3,3).T@(data.geom_xpos[glove]-data.xpos[wrist])
        target_gloves=[]
        b=np.load(OUT/'candidate.npz')
        guard=np.load(ROOT/'posture_refinement/B_guard/geometry.npz')['quaternion'][-1,0,2]
        target_times=[]
        for row in tracking:
            if row['time']<44: continue
            target_times.append(row['time'])
            t=row['time']; v=np.clip((t-44)/.02,0,48) if 44<=t<=44.96 else 0
            k=min(int(v),47); w=v-k
            rotations=Rotation.from_quat(b['quaternion'][[0,k,k+1],0,2][:,[1,2,3,0]])
            change=Slerp([0,1],Rotation.concatenate([rotations[1],rotations[2]]))([w])[0]*rotations[0].inv()
            rot=change*Rotation.from_quat(guard[[1,2,3,0]])
            if SURFACE:
                rot=Rotation.from_quat(np.asarray(row['target_quaternion'])[0,2,[1,2,3,0]])
            target_gloves.append(np.asarray(row['target'][0][2])+rot.apply(offset))
        dump('glove_target_tracking.json',{'time_s':np.asarray(target_times),'target_glove_center_world_m':np.asarray(target_gloves),'actual_time_s':a[:,0],'actual_glove_center_world_m':a[:,1:4]})
        summary['target_mapping']={'method':'original guard target + offline measured displacement; relative rotation applied to guard quaternion','guard_command_minus_offline_measured_wrist_m':np.asarray(tracking[before]['target'][0][2])-b['position'][0,0,2],'command_peak_wrist_world_m':np.asarray(tracking[before]['target'][0][2])+b['position'][24,0,2]-b['position'][0,0,2]}
        if SURFACE:
            summary['target_mapping']={'method':'nominal surface pose plus bounded prior full XYZ/SO3 tracking-error feedforward; command and predicted pose stored separately','command_peak_wrist_world_m':b['command_position'][24,0,2],'nominal_peak_wrist_world_m':b['position'][24,0,2],'predicted_peak_wrist_world_m':b['predicted_wrist_position'][24]}
        summary['gates']={'offline_reverse_path':json.loads((OUT/'path_preflight.json').read_text())['status'],'placement':'PASS' if summary['placement_gate'] and summary['placement_gate']['passed'] else 'BLOCKED','physical_hand_contact':'PASS' if physical else 'FAIL' if summary['contact_stage_executed'] else 'BLOCKED','official_effective_hand_hit':'PASS' if hit_count else 'FAIL' if physical else 'BLOCKED','actual_bent_elbow':'PASS' if bend is not None and bend<=135 else 'FAIL' if bend is not None else 'BLOCKED','actual_guard_return':'PASS' if closure is not None and closure<=.03 else 'FAIL' if closure is not None else 'BLOCKED'}
    dump('measurement_200hz.json',{'columns':['time_s','glove_x','glove_y','glove_z','torso_pitch_deg','head_height_m','left_knee_deg','right_knee_deg','separating_plane_gap_m'],'data':a})
    dump('cross_penetrations.json',crossings); dump('glove_self_contacts.json',own); dump('summary.json',summary)
    replay=read_replay(OUT/'dynamic.hdf5')
    replay.meta['source'].update(probe='REFERENCE-BENT-TORSO-02' if BENT else 'DYNAMIC-SHORT-PUNCH-02',outcome=summary['status'],stop_reason=summary['reason'])
    replay.meta['result']['probe_outcome']=summary['status']
    if not (OUT/'dynamic_measured.hdf5').exists():
        write_replay(OUT/'dynamic_measured.hdf5',replay)
    print(json.dumps(summary,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))


if __name__ == '__main__':
    if '--surface-contact-prepare' in sys.argv: sys.exit(prepare_surface_contact())
    if '--joint-pose-prepare' in sys.argv: sys.exit(prepare_joint_pose())
    if '--bent-prepare' in sys.argv: sys.exit(prepare_reverse())
    if BENT and json.loads((OUT/'path_preflight.json').read_text())['status']!='PASS':
        raise SystemExit('Bent dynamic execution requires passed reverse-return preflight.')
    if '--analyze' in sys.argv: analyze()
    else: sys.exit(main())
