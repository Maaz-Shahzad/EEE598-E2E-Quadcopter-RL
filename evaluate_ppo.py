"""Evaluate a trained PPO quadrotor racing policy.

Default: deterministic evaluation with no time limit; stop at 6 completed laps
or on collision/out-of-bounds. Use --max-time SECONDS for a time-limited run.
"""
import argparse, csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
from stable_baselines3 import PPO
from quad_env import QuadrotorRacingEnv

TARGET_LAPS = 6

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="models/quad_e2e_ppo_5M/quad_e2e_ppo_5M_final.zip")
    p.add_argument("--episodes",type=int,default=5)
    p.add_argument("--seed",type=int,default=1000)
    p.add_argument("--max-time",type=float,default=None,
                   help="Optional evaluation time limit [s]. Omit for no time limit.")
    p.add_argument("--output-dir",default="evaluation/quad_e2e_ppo")
    return p.parse_args()

def eval_episode(model,env,seed,ep,max_time=None):
    obs,_=env.reset(seed=seed)
    original_max_steps=env.max_steps
    env.max_steps=np.iinfo(np.int64).max  # disable 1200-step training horizon
    traj=[env.quad.p.copy()]; rows=[]; reward_sum=0.; gates=0; laps=0
    crossing_times=[]; lap_times=[]; lap_start=0.
    terminated=truncated=False; stop_reason=None
    try:
        while True:
            action,_=model.predict(obs,deterministic=True)
            obs,reward,env_terminated,env_truncated,info=env.step(action)
            reward_sum+=float(reward); traj.append(env.quad.p.copy())
            t=env.current_step*env.dt
            if info["gate_passed"]:
                gates+=1; crossing_times.append(t)
                if gates % len(env.gates)==0:
                    laps+=1; lap_times.append(t-lap_start); lap_start=t
            rows.append(dict(
                episode=ep,step=env.current_step,time_s=t,
                x=env.quad.p[0],y=env.quad.p[1],z=env.quad.p[2],
                vx=env.quad.v[0],vy=env.quad.v[1],vz=env.quad.v[2],
                roll=env.quad.euler[0],pitch=env.quad.euler[1],yaw=env.quad.euler[2],
                p=env.quad.rates[0],q=env.quad.rates[1],r=env.quad.rates[2],
                rpm_1=env.quad.omega[0],rpm_2=env.quad.omega[1],
                rpm_3=env.quad.omega[2],rpm_4=env.quad.omega[3],
                action_1=float(action[0]),action_2=float(action[1]),
                action_3=float(action[2]),action_4=float(action[3]),
                reward=float(reward),current_gate=int(info["current_gate"]),
                gate_passed=bool(info["gate_passed"]),
                gate_collision=bool(info["gate_collision"]),
                ground_collision=bool(info["ground_collision"]),
                out_of_bounds=bool(info.get("out_of_bounds",False))))
            collision=(bool(info["gate_collision"]) or bool(info["ground_collision"])
                       or bool(info.get("out_of_bounds",False)))
            if laps>=TARGET_LAPS:
                stop_reason="six_laps"; break
            if collision or env_terminated:
                stop_reason="collision"; terminated=True; break
            if max_time is not None and t>=max_time:
                stop_reason="time_limit"; truncated=True; break
            if env_truncated:
                stop_reason="environment_truncation"; truncated=True; break
    finally:
        env.max_steps=original_max_steps
    last=rows[-1] if rows else {}
    collision_type=("gate" if last.get("gate_collision") else
                    "ground" if last.get("ground_collision") else
                    "out_of_bounds" if last.get("out_of_bounds") else "none")
    completed_six=laps>=TARGET_LAPS
    return dict(episode=ep,seed=seed,steps=env.current_step,
        duration_s=env.current_step*env.dt,total_reward=reward_sum,
        gates_passed=gates,completed_laps=laps,completed_six_laps=completed_six,
        six_lap_time_s=(lap_start if completed_six else np.nan),
        gate_crossing_times=crossing_times,lap_times=lap_times,
        terminated=terminated,truncated=truncated,stop_reason=stop_reason,
        collision_type=collision_type,trajectory=np.asarray(traj),rows=rows)

def write_rows(rows,path):
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

# def plot_episode(res,env,path):
#     tr=res["trajectory"]; fig,ax=plt.subplots(figsize=(8,7))
#     for i,g in enumerate(env.gates):
#         x,y,_,yaw=g; tang=np.array([-np.sin(yaw),np.cos(yaw)])*.5*env.gate_size
#         a=np.array([x,y])-tang; b=np.array([x,y])+tang
#         ax.plot([a[0],b[0]],[a[1],b[1]],linewidth=3); ax.text(x+.08,y+.08,f"G{i+1}")
#     ax.plot(tr[:,0],tr[:,1],label="PPO trajectory")
#     ax.scatter(tr[0,0],tr[0,1],s=60,label="Start")
#     ax.scatter(tr[-1,0],tr[-1,1],marker="x",s=70,label="End")
#     ax.set(xlabel="World x [m]",ylabel="World y [m]",
#            title=f"Episode {res['episode']} | Gates {res['gates_passed']} | Laps {res['completed_laps']} | Reward {res['total_reward']:.1f}")
#     ax.axis("equal"); ax.grid(True); ax.legend(); fig.tight_layout()
#     fig.savefig(path,dpi=200); plt.close(fig)

def plot_velocity_episode(res,env,path):
    tr=res["trajectory"]
    rows=res["rows"]
    if len(tr)<2 or not rows:
        return

    # trajectory contains the initial position plus one point per environment step.
    # Use the velocity recorded after each step to color the corresponding segment.
    speeds=np.array([np.linalg.norm([row["vx"],row["vy"],row["vz"]]) for row in rows],dtype=float)
    points=tr[:,:2].reshape(-1,1,2)
    segments=np.concatenate([points[:-1],points[1:]],axis=1)
    n=min(len(segments),len(speeds))
    segments=segments[:n]; speeds=speeds[:n]

    fig,ax=plt.subplots(figsize=(8,7))

    # Paper-style gates: black line segments with gate labels.
    for i,g in enumerate(env.gates):
        x,y,_,yaw=g
        tang=np.array([-np.sin(yaw),np.cos(yaw)])*.5*env.gate_size
        a=np.array([x,y])-tang; b=np.array([x,y])+tang
        ax.plot([a[0],b[0]],[a[1],b[1]],color="black",linewidth=2.5)
        ax.scatter([a[0],b[0]],[a[1],b[1]],color="black",s=18,zorder=4)
        ax.text(x+.08,y+.08,f"G{i+1}")

    # Use the same 0--7 m/s range as Fig. 3 when possible, while allowing
    # faster trajectories to remain visible instead of clipping their scale.
    vmax=max(7.0,float(np.nanmax(speeds)))
    norm=Normalize(vmin=0.0,vmax=vmax)
    lc=LineCollection(segments,cmap="jet",norm=norm,linewidth=2.2)
    lc.set_array(speeds)
    ax.add_collection(lc)

    ax.scatter(tr[0,0],tr[0,1],s=45,color="black",marker="o",label="Start",zorder=5)
    ax.scatter(tr[-1,0],tr[-1,1],s=55,color="black",marker="x",label="End",zorder=5)

    total_time=res["six_lap_time_s"] if np.isfinite(res["six_lap_time_s"]) else res["duration_s"]
    ax.text(0.98,0.98,f"Total time: {total_time:.2f} s",transform=ax.transAxes,ha="right",va="top")
    ax.set(xlabel="World x [m]",ylabel="World y [m]",
           title=f"Episode {res['episode']} | Velocity-colored trajectory")
    ax.axis("equal"); ax.grid(True)
    cbar=fig.colorbar(lc,ax=ax,pad=0.02)
    cbar.set_label("V [m/s]")
    fig.tight_layout()
    fig.savefig(path,dpi=200)
    plt.close(fig)

def bootstrap_ci(values,statistic,reps=5000,seed=12345):
    v=np.asarray(values,dtype=float); v=v[np.isfinite(v)]
    if v.size<2: return None
    rng=np.random.default_rng(seed); boot=np.empty(reps)
    for i in range(reps): boot[i]=statistic(rng.choice(v,size=v.size,replace=True))
    lo,hi=np.percentile(boot,[2.5,97.5])
    return float(statistic(v)),float(lo),float(hi)

def write_stats(results,path):
    rewards=np.array([r["total_reward"] for r in results],float)
    ep_laps=np.array([np.mean(r["lap_times"]) if r["lap_times"] else np.nan for r in results],float)
    six_times=np.array([r["six_lap_time_s"] for r in results],float)
    six_ok=np.array([r["completed_six_laps"] for r in results],float)
    collision=np.array([r["collision_type"]!="none" for r in results],float)
    rows=[]
    def add(q,u,v,m,fn):
        z=bootstrap_ci(v,fn)
        if z:
            est,lo,hi=z; rows.append(dict(quantity=q,metric=m,estimate=est,ci95_low=lo,ci95_high=hi,unit=u,n=int(np.sum(np.isfinite(v)))))
    add("episode_reward","",rewards,"mean",np.mean); add("episode_reward","",rewards,"median",np.median)
    add("episode_mean_lap_time","s",ep_laps,"mean",np.mean); add("episode_mean_lap_time","s",ep_laps,"median",np.median)
    add("six_lap_completion_time","s",six_times,"mean",np.mean); add("six_lap_completion_time","s",six_times,"median",np.median)
    add("six_lap_completion_rate","%",six_ok,"mean",lambda x:100*np.mean(x))
    add("episode_collision_rate","%",collision,"mean",lambda x:100*np.mean(x))
    if rows:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return rows

def main():
    a=parse_args()
    if a.max_time is not None and a.max_time<=0: raise ValueError("--max-time must be positive.")
    root=Path(__file__).resolve().parent
    model_path=Path(a.model); model_path=model_path if model_path.is_absolute() else root/model_path
    out=Path(a.output_dir); out=out if out.is_absolute() else root/out; out.mkdir(parents=True,exist_ok=True)
    if not model_path.exists(): raise FileNotFoundError(f"Model not found: {model_path}")
    print("Loading model:",model_path); print("Target laps :",TARGET_LAPS)
    print("Max time    : none" if a.max_time is None else f"Max time    : {a.max_time:g} s")
    model=PPO.load(str(model_path),device="cpu"); env=QuadrotorRacingEnv(); results=[]
    print("\n"+"="*72+"\nDETERMINISTIC PPO EVALUATION\n"+"="*72)
    for ep in range(1,a.episodes+1):
        r=eval_episode(model,env,a.seed+ep-1,ep,a.max_time); results.append(r)
        write_rows(r["rows"],out/f"episode_{ep:03d}_trajectory.csv")
        # plot_episode(r,env,out/f"episode_{ep:03d}_top_view.png")
        plot_velocity_episode(r,env,out/f"episode_{ep:03d}_velocity.png")
        lt=", ".join(f"{x:.3f}s" for x in r["lap_times"]) or "none"
        print(f"Episode {ep:3d} | seed={r['seed']} | time={r['duration_s']:.2f}s | reward={r['total_reward']:.2f} | gates={r['gates_passed']} | laps={r['completed_laps']} | collision={r['collision_type']} | stop={r['stop_reason']}")
        print("              lap times:",lt)
    fields=["episode","seed","steps","duration_s","total_reward","gates_passed","completed_laps","completed_six_laps","six_lap_time_s","lap_times_s","terminated","truncated","stop_reason","collision_type"]
    with (out/"evaluation_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in results:
            w.writerow(dict(episode=r["episode"],seed=r["seed"],steps=r["steps"],duration_s=r["duration_s"],
                total_reward=r["total_reward"],gates_passed=r["gates_passed"],completed_laps=r["completed_laps"],
                completed_six_laps=r["completed_six_laps"],six_lap_time_s=("" if not np.isfinite(r["six_lap_time_s"]) else r["six_lap_time_s"]),
                lap_times_s=";".join(f"{x:.4f}" for x in r["lap_times"]),terminated=r["terminated"],
                truncated=r["truncated"],stop_reason=r["stop_reason"],collision_type=r["collision_type"]))
    rewards=np.array([r["total_reward"] for r in results]); gates=np.array([r["gates_passed"] for r in results])
    laps=np.array([r["completed_laps"] for r in results]); dur=np.array([r["duration_s"] for r in results])
    all_laps=[x for r in results for x in r["lap_times"]]
    six=np.array([r["six_lap_time_s"] for r in results if np.isfinite(r["six_lap_time_s"])])
    n6=sum(r["completed_six_laps"] for r in results); nc=sum(r["collision_type"]!="none" for r in results)
    print("\n"+"="*72+"\nSUMMARY\n"+"="*72)
    print(f"Episodes              : {len(results)}\nMean reward           : {rewards.mean():.2f}\nMean gates passed     : {gates.mean():.2f}\nMean completed laps   : {laps.mean():.2f}\nMean duration         : {dur.mean():.2f} s")
    print(f"Mean lap time         : {np.mean(all_laps):.3f} s" if all_laps else "Mean lap time         : no complete laps")
    print(f"Best lap time         : {np.min(all_laps):.3f} s" if all_laps else "Best lap time         : no complete laps")
    print(f"6-lap completion rate : {n6}/{len(results)} ({100*n6/len(results):.1f}%)")
    print(f"Collision rate        : {nc}/{len(results)} ({100*nc/len(results):.1f}%)")
    print(f"Mean 6-lap time       : {six.mean():.3f} s" if six.size else "Mean 6-lap time       : no completed 6-lap runs")
    print(f"Best 6-lap time       : {six.min():.3f} s" if six.size else "Best 6-lap time       : no completed 6-lap runs")
    stats=write_stats(results,out/"statistical_summary.csv")
    if stats:
        print("\n"+"="*72+"\nSTATISTICAL SUMMARY (95% bootstrap CI)\n"+"="*72)
        for row in stats:
            unit=(" "+row["unit"]) if row["unit"] else ""
            print(f"{row['quantity']:25s} {row['metric']:6s}: {row['estimate']:.4f}{unit} [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]")
    print("\nResults saved to:",out); env.close()

if __name__=="__main__":
    main()
