"""3D inference visualization for a trained PPO quadrotor racing policy.

Runs the real QuadrotorRacingEnv and renders the resulting state trajectory.
The simulator uses +z down; visualization converts to height h=-z so up appears up.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import colors
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
import numpy as np
from stable_baselines3 import PPO
from quad_env import QuadrotorRacingEnv


def parse_args():
    p=argparse.ArgumentParser(description="Run PPO inference and create a 3D quadrotor animation.")
    p.add_argument("--model",required=True)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--seed",type=int,default=1000)
    p.add_argument("--laps",type=int,default=6)
    p.add_argument("--max-time",type=float,default=None)
    p.add_argument("--output-dir",default="visualization/ppo")
    p.add_argument("--save-video",action="store_true")
    p.add_argument("--velocity-color",action="store_true",help="Color the accumulated 3D trajectory by speed magnitude.")
    p.add_argument("--show",action="store_true")
    p.add_argument("--fps",type=int,default=30)
    p.add_argument("--playback-speed",type=float,default=1.0)
    p.add_argument("--camera",choices=["fixed","top","follow"],default="fixed")
    p.add_argument("--trail-seconds",type=float,default=3.0)
    p.add_argument("--dpi",type=int,default=140)
    return p.parse_args()


def euler_to_rotation(e):
    r,p,y=e; cr,sr=np.cos(r),np.sin(r); cp,sp=np.cos(p),np.sin(p); cy,sy=np.cos(y),np.sin(y)
    rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]],float)
    ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]],float)
    rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]],float)
    return rz@ry@rx


def vis_point(p):
    p=np.asarray(p,float); return np.array([p[0],p[1],-p[2]])


def vis_vector(v):
    v=np.asarray(v,float); return np.array([v[0],v[1],-v[2]])


def run_episode(model,env,seed,target_laps,max_time):
    obs,_=env.reset(seed=seed); old_max=env.max_steps; env.max_steps=np.iinfo(np.int64).max
    states=[]; gates=laps=0; reward_sum=0.; reason="unknown"
    def record(action,reward,info):
        states.append(dict(step=int(env.current_step),time=float(env.current_step*env.dt),position=env.quad.p.copy(),velocity=env.quad.v.copy(),euler=env.quad.euler.copy(),rates=env.quad.rates.copy(),omega=env.quad.omega.copy(),action=np.asarray(action,float).copy(),reward=float(reward),target_gate=int(env.current_gate),gate_passed=bool(info.get("gate_passed",False)),gate_collision=bool(info.get("gate_collision",False)),ground_collision=bool(info.get("ground_collision",False))))
    record(np.full(4,np.nan),0.,{})
    try:
        while True:
            action,_=model.predict(obs,deterministic=True)
            obs,reward,terminated,truncated,info=env.step(action); reward_sum+=float(reward)
            if info["gate_passed"]:
                gates+=1
                if gates%len(env.gates)==0: laps+=1
            record(action,reward,info); t=env.current_step*env.dt
            if laps>=target_laps: reason="lap_target"; break
            if terminated: reason="collision"; break
            if max_time is not None and t>=max_time: reason="time_limit"; break
            if truncated: reason="environment_truncation"; break
    finally: env.max_steps=old_max
    return dict(seed=seed,states=states,reward=reward_sum,gates=gates,laps=laps,stop_reason=reason,duration=states[-1]["time"])


def save_csv(result,path):
    fields=["step","time_s","x","y","z","vx","vy","vz","roll","pitch","yaw","p","q","r","omega_1","omega_2","omega_3","omega_4","action_1","action_2","action_3","action_4","reward","target_gate","gate_passed","gate_collision","ground_collision"]
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for s in result["states"]:
            w.writerow(dict(step=s["step"],time_s=s["time"],x=s["position"][0],y=s["position"][1],z=s["position"][2],vx=s["velocity"][0],vy=s["velocity"][1],vz=s["velocity"][2],roll=s["euler"][0],pitch=s["euler"][1],yaw=s["euler"][2],p=s["rates"][0],q=s["rates"][1],r=s["rates"][2],omega_1=s["omega"][0],omega_2=s["omega"][1],omega_3=s["omega"][2],omega_4=s["omega"][3],action_1=s["action"][0],action_2=s["action"][1],action_3=s["action"][2],action_4=s["action"][3],reward=s["reward"],target_gate=s["target_gate"],gate_passed=s["gate_passed"],gate_collision=s["gate_collision"],ground_collision=s["ground_collision"]))


def gate_vertices(gate,size):
    x,y,z,yaw=gate; c=np.array([x,y,z],float); lat=np.array([-np.sin(yaw),np.cos(yaw),0.]); vert=np.array([0.,0.,1.]); h=size/2
    q=[c-h*lat-h*vert,c+h*lat-h*vert,c+h*lat+h*vert,c-h*lat+h*vert]; q.append(q[0])
    return np.asarray([vis_point(v) for v in q])


def animate(result,env,out_path,fps,speed,camera,trail_seconds,dpi,show,velocity_color=False):
    states=result["states"]; dt=env.dt
    # Simulation steps per output frame. speed=1 gives approximately real-time playback.
    frame_step=max(1,int(round(speed/(fps*dt))))
    inds=list(range(0,len(states),frame_step))
    if inds[-1]!=len(states)-1: inds.append(len(states)-1)
    pos=np.asarray([vis_point(s["position"]) for s in states]); gverts=[gate_vertices(g,env.gate_size) for g in env.gates]
    fig=plt.figure(figsize=(10,8)); ax=fig.add_subplot(111,projection="3d")
    gx=env.gates[:,0]; gy=env.gates[:,1]; gh=-env.gates[:,2]
    xmin=min(pos[:,0].min(),gx.min())-1; xmax=max(pos[:,0].max(),gx.max())+1
    ymin=min(pos[:,1].min(),gy.min())-1; ymax=max(pos[:,1].max(),gy.max())+1
    hmin=min(0.,pos[:,2].min(),gh.min())-.25; hmax=max(pos[:,2].max(),gh.max())+1
    glines=[]
    for i,gv in enumerate(gverts):
        line,=ax.plot(gv[:,0],gv[:,1],gv[:,2],linewidth=3); glines.append(line); c=vis_point(env.gates[i,:3]); ax.text(c[0],c[1],c[2]+.62,f"G{i+1}")
    speed_values=np.asarray([np.linalg.norm(s["velocity"]) for s in states],float)
    speed_path=None
    if velocity_color:
        # Build one 3D line segment between every pair of consecutive states.
        # Segment color is the mean speed at its two endpoints.
        segments=np.stack([pos[:-1],pos[1:]],axis=1)
        segment_speeds=0.5*(speed_values[:-1]+speed_values[1:])
        vmin=float(np.nanmin(segment_speeds)); vmax=float(np.nanmax(segment_speeds))
        if np.isclose(vmin,vmax): vmax=vmin+1e-9
        norm=colors.Normalize(vmin=vmin,vmax=vmax)
        speed_path=Line3DCollection(segments[:1],cmap="viridis",norm=norm,linewidth=2.5,alpha=.95)
        speed_path.set_array(segment_speeds[:1])
        # Matplotlib 3D axes cannot autoscale an empty Line3DCollection,
        # so seed it with the first real trajectory segment.
        ax.add_collection3d(speed_path)
        cbar=fig.colorbar(speed_path,ax=ax,pad=.10,shrink=.72)
        cbar.set_label("Speed [m/s]")
    else:
        ax.plot(pos[:,0],pos[:,1],pos[:,2],linewidth=1,alpha=.25,label="Full trajectory")
    trail,=ax.plot([],[],[],linewidth=2.5,label="Recent trajectory"); arm1,=ax.plot([],[],[],linewidth=4); arm2,=ax.plot([],[],[],linewidth=4); forward,=ax.plot([],[],[],linewidth=3); vel,=ax.plot([],[],[],linewidth=2); dot,=ax.plot([],[],[],marker="o",markersize=6); txt=ax.text2D(.02,.96,"",transform=ax.transAxes)
    arm=.22; ba=np.array([[-arm,0,0],[arm,0,0]]); bb=np.array([[0,-arm,0],[0,arm,0]]); bf=np.array([[0,0,0],[arm*1.35,0,0]])
    trail_n=max(2,int(trail_seconds/dt)); ax.set_xlabel("World x [m]"); ax.set_ylabel("World y [m]"); ax.set_zlabel("Height = -world z [m]"); ax.set_title(f"PPO inference | seed {result['seed']} | {result['laps']} laps | {result['stop_reason']}"); ax.legend(loc="upper left")
    def fixed(top=False):
        ax.set_xlim(xmin,xmax); ax.set_ylim(ymin,ymax); ax.set_zlim(hmin,hmax); ax.view_init(elev=88 if top else 28,azim=-90 if top else -55)
    fixed(camera=="top")
    def update(k):
        i=inds[k]; s=states[i]; pw=s["position"]; p=vis_point(pw); R=euler_to_rotation(s["euler"])
        a=np.asarray([vis_point(pw+R@q) for q in ba]); b=np.asarray([vis_point(pw+R@q) for q in bb]); f=np.asarray([vis_point(pw+R@q) for q in bf])
        arm1.set_data_3d(a[:,0],a[:,1],a[:,2]); arm2.set_data_3d(b[:,0],b[:,1],b[:,2]); forward.set_data_3d(f[:,0],f[:,1],f[:,2]); dot.set_data_3d([p[0]],[p[1]],[p[2]])
        vv=vis_vector(s["velocity"]); ve=p+.12*vv; vel.set_data_3d([p[0],ve[0]],[p[1],ve[1]],[p[2],ve[2]])
        j=max(0,i-trail_n); trail.set_data_3d(pos[j:i+1,0],pos[j:i+1,1],pos[j:i+1,2])
        if speed_path is not None:
            # Reveal the color-coded path progressively as the quadrotor flies.
            speed_path.set_segments(segments[:i])
            speed_path.set_array(segment_speeds[:i])
        for gi,line in enumerate(glines): line.set_linewidth(6 if gi==s["target_gate"] else 2.5)
        if camera=="follow":
            ax.set_xlim(p[0]-2.4,p[0]+2.4); ax.set_ylim(p[1]-2.4,p[1]+2.4); ax.set_zlim(max(0,p[2]-1.4),p[2]+1.4); ax.view_init(elev=25,azim=-55)
        u=s["action"]; us="initial state" if np.isnan(u).any() else "u=["+", ".join(f"{x:+.2f}" for x in u)+"]"
        txt.set_text(f"t = {s['time']:.2f} s\ntarget = G{s['target_gate']+1}\n{us}\nspeed = {np.linalg.norm(s['velocity']):.2f} m/s")
        artists=[trail,arm1,arm2,forward,vel,dot,txt,*glines]
        if speed_path is not None: artists.append(speed_path)
        return tuple(artists)
    ani=FuncAnimation(fig,update,frames=len(inds),interval=1000/fps,blit=False,repeat=False)
    if out_path is not None:
        try:
            ani.save(str(out_path),writer=FFMpegWriter(fps=fps,bitrate=3500),dpi=dpi); print("Saved video:",out_path)
        except (FileNotFoundError,RuntimeError) as exc:
            gif=out_path.with_suffix(".gif"); print(f"FFmpeg unavailable ({exc}). Saving GIF instead..."); ani.save(str(gif),writer=PillowWriter(fps=min(fps,30)),dpi=min(dpi,110)); print("Saved GIF:",gif)
    if show: plt.show()
    else: plt.close(fig)


def main():
    a=parse_args()
    if a.episodes<1 or a.laps<1: raise ValueError("--episodes and --laps must be >= 1")
    if a.max_time is not None and a.max_time<=0: raise ValueError("--max-time must be positive")
    if a.fps<=0 or a.playback_speed<=0: raise ValueError("--fps and --playback-speed must be positive")
    root=Path(__file__).resolve().parent; mp=Path(a.model); mp=mp if mp.is_absolute() else root/mp; out=Path(a.output_dir); out=out if out.is_absolute() else root/out; out.mkdir(parents=True,exist_ok=True)
    if not mp.exists(): raise FileNotFoundError(f"Model not found: {mp}")
    print("Loading:",mp); model=PPO.load(str(mp),device="cpu"); env=QuadrotorRacingEnv()
    for ep in range(1,a.episodes+1):
        seed=a.seed+ep-1; r=run_episode(model,env,seed,a.laps,a.max_time); print(f"Episode {ep} | seed={seed} | time={r['duration']:.2f}s | reward={r['reward']:.2f} | gates={r['gates']} | laps={r['laps']} | stop={r['stop_reason']}")
        cp=out/f"episode_{ep:03d}_states.csv"; save_csv(r,cp); print("Saved states:",cp)
        if a.save_video or a.show: animate(r,env,out/f"episode_{ep:03d}_3d.mp4" if a.save_video else None,a.fps,a.playback_speed,a.camera,a.trail_seconds,a.dpi,a.show,a.velocity_color)
    env.close()

if __name__=="__main__": main()
