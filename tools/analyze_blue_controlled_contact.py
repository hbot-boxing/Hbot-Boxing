import json
import sys
from pathlib import Path
import hashlib
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import find_peaks
sys.path.insert(0, '/mnt/hbotdata/tmp/HoloMotion')
from holoboxing.data.contract import CompetitionAssets
from holoboxing.data.robot import load_scene_model
from holoboxing.data.records import scene_layout
if '--distance-plan' in sys.argv:
    ROOT=Path('/mnt/hbotdata/tmp/reference_distance_punch_plan_20261201')
    ROOT.mkdir(exist_ok=True)
    SOURCE=Path('/home/yjh/H-Bot/match_01M89EY0ZSNXRC6K3GPQV78GJ7.hdf5')
    model=load_scene_model(CompetitionAssets.load('/mnt/hbotdata/tmp/HoloMotion/thirdparties/HoloMotion_assets/holoboxing'))
    names,roots,joints,_=scene_layout(model)
    data=mujoco.MjData(model)
    with h5py.File(SOURCE,'r') as f:
        meta=json.loads(f['meta/json'][()]); state=f['frames/state'][:]; times=f['frames/time'][:]; rounds=f['frames/round'][:]
        events=[json.loads(v) for v in f['events/json'][:]]
    valid=np.isfinite(state).all(1)
    boundary=np.r_[True,np.diff(rounds)!=0]
    qstates=[]; features=[]; arms=[]; surface_contacts=[]
    for i,s in enumerate(state):
        for role,side in enumerate(['red','blue']):
            schema=meta['state_schema']['robots'][side]; fields=schema['fields']; sn=schema['joint_names']
            qi=roots[role][0]; ji=joints[role][0]
            for key,offset,size in [('root_position',qi,3),('root_quaternion',qi+3,4)]:
                field=fields[key]; data.qpos[offset:offset+size]=s[field['offset']:field['offset']+size]
            field=fields['joint_position']; vals=s[field['offset']:field['offset']+field['size']]
            data.qpos[ji]=vals[[sn.index(n) for n in names]]
        mujoco.mj_forward(model,data); qstates.append(data.qpos.copy())
        red=data.xpos[model.body('p1_pelvis').id]; blue=data.xpos[model.body('p2_pelvis').id]
        if i and max(np.linalg.norm(data.qpos[qi:qi+3]-qstates[i-1][qi:qi+3]) for qi,_ in roots)>.05:boundary[i]=True
        torso=model.body('p2_torso_link').id; head=model.body('p2_head_link').id
        rot=data.xmat[model.body('p2_pelvis').id].reshape(3,3)
        tr=data.xmat[torso].reshape(3,3)
        forward=rot[:,0].copy(); forward[2]=0; forward/=np.linalg.norm(forward)
        lateral=np.cross([0,0,1],forward)
        pitch=np.degrees(np.arctan2(-tr[2,0],np.linalg.norm(tr[:2,0])))
        toward=red-blue; yaw_error=np.degrees(np.arccos(np.clip(forward[:2]@toward[:2]/np.linalg.norm(toward[:2]),-1,1)))
        knee=[np.degrees(data.qpos[model.joint('p2_'+v+'_knee_joint').qposadr[0]]) for v in ['left','right']]
        waist=np.degrees(data.qpos[model.joint('p2_waist_pitch_joint').qposadr[0]])
        features.append([times[i],np.linalg.norm(toward[:2]),pitch,data.xpos[head,2],blue[2],waist,*knee,yaw_error,*blue,*red])
        pair=[]
        for side in ['left','right']:
            shoulder,elbow,wrist=[data.xpos[model.body('p2_'+side+'_'+v+'_link').id].copy() for v in ['shoulder_roll','elbow','wrist_yaw']]
            glove=data.geom_xpos[model.geom('p2_'+side+'_glove_collision').id].copy()
            u=shoulder-elbow; v=wrist-elbow
            angle=np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1)))
            delta=glove-shoulder
            extension=np.linalg.norm(wrist-shoulder)/(np.linalg.norm(u)+np.linalg.norm(v))
            torso_delta=glove-data.xpos[model.body('p1_torso_link').id]
            pair.append([angle,extension,delta@forward,delta@lateral,delta[2],*glove,*shoulder,*wrist,np.linalg.norm(torso_delta),*(rot.T@(glove-blue))])
        arms.append(pair)
    a=np.array(arms); f=np.array(features); good=valid&~boundary
    cycles=[]
    for side in range(2):
        x=a[:,side,2]
        peaks,props=find_peaks(x,prominence=.05,distance=8)
        minima,_=find_peaks(-x,distance=4)
        for peak in peaks:
            left=minima[(minima<peak)&(minima>=peak-30)]; right=minima[(minima>peak)&(minima<=peak+30)]
            if not len(left) or not len(right):continue
            start=int(left[-1]); end=int(right[0]); peak=int(peak)
            if not good[start:end+1].all() or min(x[peak]-x[start],x[peak]-x[end])<.05:continue
            dt=np.diff(times[start:end+1]); glove=a[start:end+1,side,5:8]; shoulder=a[start:end+1,side,8:11]
            speed=np.linalg.norm(np.diff(glove,axis=0)/dt[:,None],axis=1)
            relspeed=np.linalg.norm(np.diff(glove-shoulder,axis=0)/dt[:,None],axis=1)
            local=a[start:end+1,side,2:5]; path=np.linalg.norm(np.diff(local[:peak-start+1],axis=0),axis=1).sum()
            direct=np.linalg.norm(local[peak-start]-local[0]); wrist=a[start:end+1,side,11:14]
            hits=[e for e in events if e.get('type')=='HIT' and e.get('actor')==1 and e.get('hand')==['left','right'][side] and start<=e.get('recorded_frame_index',-1)<end]
            cycles.append({'hand':['left','right'][side],'frames':[start,peak,end],'time_s':times[[start,peak,end]].tolist(),'distance_m':float(np.median(f[start:end+1,1])),'distance_range_m':[float(f[start:end+1,1].min()),float(f[start:end+1,1].max())],'elbow_range_deg':[float(a[start:end+1,side,0].min()),float(a[start:end+1,side,0].max())],'elbow_at_forward_peak_deg':float(a[peak,side,0]),'extension_at_peak':float(a[peak,side,1]),'outbound_s':float(times[peak]-times[start]),'return_s':float(times[end]-times[peak]),'advance_shoulder_forward_m':float(x[peak]-x[start]),'retract_shoulder_forward_m':float(x[peak]-x[end]),'path_straightness':float(direct/path) if path else 0.,'world_glove_displacement_m':float(np.linalg.norm(glove[peak-start]-glove[0])),'world_glove_speed_peak_50hz_mps':float(speed.max()),'shoulder_relative_speed_peak_50hz_mps':float(relspeed.max()),'blue_root_delta_world_m':(f[peak,9:12]-f[start,9:12]).tolist(),'shoulder_delta_world_m':(shoulder[peak-start]-shoulder[0]).tolist(),'arm_delta_world_m':((glove[peak-start]-shoulder[peak-start])-(glove[0]-shoulder[0])).tolist(),'torso_pitch_median_deg':float(np.median(f[start:end+1,2])),'head_height_median_m':float(np.median(f[start:end+1,3])),'pelvis_height_median_m':float(np.median(f[start:end+1,4])),'waist_pitch_median_deg':float(np.median(f[start:end+1,5])),'knee_median_deg':np.median(f[start:end+1,6:8],axis=0).tolist(),'yaw_error_median_deg':float(np.median(f[start:end+1,8])),'glove_to_opponent_torso_origin_min_m':float(a[start:end+1,side,14].min()),'wrist_minus_shoulder_world_start_m':((wrist[0]-shoulder[0])).tolist(),'glove_offset_wrist_world_start_m':(glove[0]-wrist[0]).tolist(),'recorded_hits':hits})
    cycles.sort(key=lambda c:c['time_s'][1])
    for i,c in enumerate(cycles):c['id']=i
    bins=[]
    for lo,hi in [(0,.65),(.65,.8),(.8,1.),(1.,1.25),(1.25,3.)]:
        cs=[c for c in cycles if lo<=c['distance_m']<hi]; mask=good&(f[:,1]>=lo)&(f[:,1]<hi)
        bins.append({'distance_m':[lo,hi],'frames':int(mask.sum()),'cycles':len(cs),'median_elbow_peak_deg':float(np.median([c['elbow_at_forward_peak_deg'] for c in cs])) if cs else None,'median_extension_peak':float(np.median([c['extension_at_peak'] for c in cs])) if cs else None,'median_pitch_deg':float(np.median(f[mask,2])) if mask.any() else None,'median_head_height_m':float(np.median(f[mask,3])) if mask.any() else None})
    h=hashlib.sha256()
    with SOURCE.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    report={'source':str(SOURCE),'sha256':h.hexdigest(),'schema':meta['state_schema'],'environment':meta['environment'],'result':meta['result'],'blue':meta['blue'],'frame_count':len(f),'boundary_frames':np.where(boundary)[0].tolist(),'valid_frames':int(valid.sum()),'distance_percentiles_m':np.percentile(f[good,1],[0,10,25,50,75,90,100]).tolist(),'bins':bins,'cycles':cycles,'cycle_method':'Actual shoulder-elbow-wrist-yaw body origins; horizontal pelvis-heading forward glove extrema, minimum 5cm outbound and return; adjacent local troughs within 0.6s each, peak spacing >=0.16s. Only complete finite cycles without >5cm either-root jumps or round boundaries. Not every detected reach cycle is a punch.','limits':['50Hz finite differences are not contact-time speed. Recorded event frame selects nearby elbow pose only.','Glove-to-torso-origin is center distance, not mesh surface clearance.','World glove displacement = shoulder displacement + shoulder-relative arm displacement as vectors; norms must not be subtracted.','Measured qpos are not original 225 targets; action_raw is lower29 actions. No controller training or dynamic probe performed.']}
    (ROOT/'reference_features.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    np.savez_compressed(ROOT/'reference_features.npz',qpos=np.array(qstates),time=times,features=f,arms=a,valid=valid,boundary=boundary,feature_columns=np.array(['time','root_xy_distance','torso_forward_pitch','head_z','pelvis_z','waist_pitch','left_knee','right_knee','yaw_error','blue_root_x','blue_root_y','blue_root_z','red_root_x','red_root_y','red_root_z']),arm_columns=np.array(['elbow_deg','extension','shoulder_forward','shoulder_lateral','shoulder_vertical','glove_x','glove_y','glove_z','shoulder_x','shoulder_y','shoulder_z','wrist_x','wrist_y','wrist_z','torso_origin_distance','pelvis_local_glove_x','pelvis_local_glove_y','pelvis_local_glove_z']))
    print(json.dumps({'distance_percentiles_m':report['distance_percentiles_m'],'boundaries':report['boundary_frames'],'bins':bins,'cycles':len(cycles),'examples':[{k:c[k] for k in ['id','hand','time_s','distance_m','elbow_at_forward_peak_deg','extension_at_peak','advance_shoulder_forward_m','torso_pitch_median_deg','head_height_median_m','path_straightness']} for c in cycles]},ensure_ascii=False))
    selected=[c for c in cycles if c['id'] in [10,138,139,140,141]]
    _,_,_,point_ids=scene_layout(model)
    for c in selected:
        start,peak,end=c['frames']; hand=['left','right'].index(c['hand']); wrist_body=model.body('p2_'+c['hand']+'_wrist_yaw_link').id
        points=[]; quats=[]; anchors=[]; wr=[]; gr=[]
        hit_rows=[]
        for index in range(start,end+1):
            data.qpos[:]=qstates[index]; mujoco.mj_forward(model,data)
            points.append(data.xpos[point_ids].copy()); quats.append(data.xquat[point_ids].copy())
            torso=model.body('p1_torso_link').id; shoulder=model.body('p2_'+c['hand']+'_shoulder_roll_link').id
            rotation=data.xmat[model.body('p2_pelvis').id].reshape(3,3)
            wr.append(rotation.T@(data.xpos[wrist_body]-data.xpos[shoulder]))
            geom=model.geom('p2_'+c['hand']+'_glove_collision').id
            gr.append(rotation.T@(data.geom_xpos[geom]-data.xpos[shoulder]))
            for hit in c['recorded_hits']:
                if index==hit['recorded_frame_index']:
                    target_body=model.body('p1_'+hit['target_body']+'_link').id
                    local=data.xmat[target_body].reshape(3,3).T@(np.array(hit['position'])-data.xpos[target_body])
                    hit_rows.append({'recorded_frame_index':index,'sim_time_s':hit['sim_time_s'],'body':hit['target_body'],'body_local_contact_position_m':local.tolist(),'elbow_near_recorded_frame_deg':float(a[index,hand,0]),'root_distance_near_frame_m':float(f[index,1]),'source':'recorded contact point mapped through nearest 50Hz body pose, not exact contact-substep pose'})
        c['contact_anchors']=hit_rows
        c['wrist_shoulder_heading_start_peak_end_m']=np.array(wr)[[0,peak-start,end-start]].tolist()
        c['glove_shoulder_heading_start_peak_end_m']=np.array(gr)[[0,peak-start,end-start]].tolist()
        c['return_position_error_heading_m']=float(np.linalg.norm(np.array(wr)[-1]-wr[0]))
        np.savez_compressed(ROOT/('segment_%03d.npz'%c['id']),qpos=np.array(qstates[start:end+1]),time=times[start:end+1],measured_five_point_position=np.array(points),measured_five_point_quaternion=np.array(quats),wrist_shoulder_heading=np.array(wr),glove_shoulder_heading=np.array(gr))
    near=[c for c in selected if c['id']!=10]; peaks=np.array([c['time_s'][1] for c in near]); ht=np.array([c['recorded_hits'][0]['sim_time_s'] for c in near])
    short=[c for c in cycles if c['elbow_at_forward_peak_deg']<=135 and c['advance_shoulder_forward_m']>=.1]
    long=[c for c in cycles if c['elbow_at_forward_peak_deg']>=155 and c['advance_shoulder_forward_m']>=.15 and c['path_straightness']>=.8]
    groups={}
    for name,cs in [('bent_candidates',short),('extended_straighter_candidates',long)]:
        groups[name]={'count':len(cs),'distance_percentiles_10_50_90_m':np.percentile([c['distance_m'] for c in cs],[10,50,90]).tolist(),'distance_range_m':[min(c['distance_m'] for c in cs),max(c['distance_m'] for c in cs)]}
    baseline=(times>=3.68)&(times<=4.20); close=(times>=38.08)&(times<=39.12)
    summary={'segments':selected,'near_peak_intervals_s':np.diff(peaks).tolist(),'near_hit_intervals_s':np.diff(ht).tolist(),'groups':groups,'posture_comparison':{'baseline_definition':'Same blue long-reach segment 3.68–4.20s; not neutral standing height','baseline_medians':dict(zip(['pitch_deg','head_z_m','pelvis_z_m','waist_pitch_deg','left_knee_deg','right_knee_deg'],np.median(f[baseline,2:8],axis=0).tolist())),'near_medians':dict(zip(['pitch_deg','head_z_m','pelvis_z_m','waist_pitch_deg','left_knee_deg','right_knee_deg'],np.median(f[close,2:8],axis=0).tolist()))},'trajectory_notes':'Individual shoulder-heading frames change with body yaw. Stored five points are measured, not policy225; do not execute directly or interpret velocity peaks as target requirements.'}
    (ROOT/'segments.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print('SELECTED',json.dumps(summary,ensure_ascii=False))
    sys.exit(0)
ROOT=Path('/mnt/hbotdata/tmp/reference_blue_controlled_contact_20261201')
ROOT.mkdir(exist_ok=True)
SOURCE=Path('/home/yjh/match_01M8NYYY055VAQQGXGFKTS9J5Z.hdf5')
model=load_scene_model(CompetitionAssets.load('/mnt/hbotdata/tmp/HoloMotion/thirdparties/HoloMotion_assets/holoboxing'))
names,roots,joints,_=scene_layout(model)
data=mujoco.MjData(model)
with h5py.File(SOURCE,'r') as f:
    meta=json.loads(f['meta/json'][()]); state=f['frames/state'][:]; times=f['frames/time'][:]
    events=[json.loads(v) for v in f['events/json'][:]]
rows=[]; qstates=[]
for i,s in enumerate(state):
    for role,side in enumerate(['red','blue']):
        fields=meta['state_schema']['robots'][side]['fields']; sn=meta['state_schema']['robots'][side]['joint_names']
        qi=roots[role][0]; ji=joints[role][0]
        data.qpos[qi:qi+3]=s[fields['root_position']['offset']:fields['root_position']['offset']+3]
        data.qpos[qi+3:qi+7]=s[fields['root_quaternion']['offset']:fields['root_quaternion']['offset']+4]
        vals=s[fields['joint_position']['offset']:fields['joint_position']['offset']+29]
        data.qpos[ji]=vals[[sn.index(n) for n in names]]
    mujoco.mj_forward(model,data); qstates.append(data.qpos.copy())
    root=data.xpos[model.body('p2_pelvis').id]; rot=data.xmat[model.body('p2_pelvis').id].reshape(3,3)
    for side in ['left','right']:
        shoulder,elbow,wrist=[data.xpos[model.body('p2_'+side+'_'+v+'_link').id].copy() for v in ['shoulder_roll','elbow','wrist_yaw']]
        glove=data.geom_xpos[model.geom('p2_'+side+'_glove_collision').id]
        u=shoulder-elbow; v=wrist-elbow
        angle=np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v),-1,1)))
        local=rot.T@(glove-shoulder)
        rows.append([times[i],int(side=='right'),angle,*glove,*local,*root,*(glove-wrist)])
a=np.array(rows).reshape(len(state),2,-1)
valid=np.isfinite(state).all(1); reset=np.r_[False,np.linalg.norm(np.diff(state[:,100:103],axis=0),axis=1)>.05]
cycles=[]
for side in range(2):
    x=a[:,side,6]; peaks,_=find_peaks(x,prominence=.03,distance=8)
    for p in peaks:
        if not 3.5<times[p]<7: continue
        lo=max(0,p-15); hi=min(len(x)-1,p+15)
        start=lo+np.argmin(x[lo:p]); end=p+1+np.argmin(x[p+1:hi+1])
        if reset[start:end+1].any() or not valid[start:end+1].all(): continue
        speed=np.linalg.norm(np.diff(a[start:end+1,side,3:6],axis=0),axis=1)/.02
        hits=[e for e in events if e.get('actor')==1 and e.get('hand')==['left','right'][side] and times[start]<=e.get('sim_time_s',0)-.02<=times[end]]
        cycles.append({'hand':['left','right'][side],'frames':[int(start),int(p),int(end)],'times_s':times[[start,p,end]].tolist(),'advance_shoulder_local_m':float(x[p]-x[start]),'return_shoulder_local_m':float(x[p]-x[end]),'elbow_range_deg':[float(a[start:end+1,side,2].min()),float(a[start:end+1,side,2].max())],'glove_speed_peak_50hz_mps':float(speed.max()),'recorded_hits':hits})
h=hashlib.sha256()
with SOURCE.open('rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
report={'source':str(SOURCE),'source_sha256':h.hexdigest(),'frames':len(state),'valid_frames':int(valid.sum()),'reset_boundaries':np.where(reset)[0].tolist(),'schema':meta['state_schema'],'source_metadata':meta.get('source'),'environment':meta.get('environment'),'score':meta.get('result'),'limits':['Measured replay kinematics only; no high-level 225-target stream in file. Lower action_raw is not a target pose.','Glove velocities are 50Hz finite differences; contact-time speed cannot be reconstructed at 200Hz.','Event simulation time is 20ms later than stored frame time, based on replay first-post-step metadata.'],'cycles':cycles}
(ROOT/'reference_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
np.savez_compressed(ROOT/'reference_measured.npz',qpos=np.array(qstates),measurements=a,time=times)
prior=Path('/mnt/hbotdata/tmp/probe_lowered_torso_single_punch_20261201/placement_diagnosis')
z=np.load(prior/'trace.npz'); qs=z['physics_qpos']; ts=z['substeps'][:,0]
shift=np.array([-.04,0.,0.]); checks=[]
for lo,hi in [(43.98,44),(44,44.96)]:
    counts=0; minimum=0.; first=None
    for t,q in zip(ts[(ts>=lo)&(ts<=hi)],qs[(ts>=lo)&(ts<=hi)]):
        data.qpos[:]=q; data.qpos[roots[1][0]:roots[1][0]+3]+=shift; mujoco.mj_forward(model,data)
        cross=[c for c in data.contact if model.body_rootid[model.geom_bodyid[c.geom1]] and model.body_rootid[model.geom_bodyid[c.geom2]] and model.body_rootid[model.geom_bodyid[c.geom1]]!=model.body_rootid[model.geom_bodyid[c.geom2]]]
        for c in cross:
            if c.dist<=0:
                counts+=1; minimum=min(minimum,float(c.dist))
                if first is None:first={'time':float(t),'geoms':[int(c.geom1),int(c.geom2)],'distance_m':float(c.dist)}
    checks.append({'interval_s':[lo,hi],'penetrating_contact_count':counts,'minimum_distance_m':minimum,'first':first})
preflight={'single_factor':'opponent relative forward placement shortened 40mm; unchanged wrist path, timing and quaternion','shift_world_m':shift.tolist(),'checks':checks,'limits':'Counterfactual measured-qpos geometry only, not dynamic contact prediction','passed':checks[0]['penetrating_contact_count']==0 and checks[1]['minimum_distance_m']>=-.01}
(ROOT/'single_factor_preflight.json').write_text(json.dumps(preflight,ensure_ascii=False,indent=2))
print(json.dumps({'selected_right_cycle':[c for c in cycles if c['frames'][0]==220],'reference_sha256':h.hexdigest(),'preflight':preflight},ensure_ascii=False))
