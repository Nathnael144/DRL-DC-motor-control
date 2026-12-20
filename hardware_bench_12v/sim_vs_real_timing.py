"""Saved simulation, loaded step: 1 ms controller (as trained), 10 ms controller (bench), and 10 ms with one step of delay."""
import torch; torch.set_num_threads(1)
import sys,os,dataclasses,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+"/../../DRL-DC-motor-control-master"); sys.path[:0]=[R,R+"/python_td3_experiments"]
from stable_baselines3 import SAC
from dc_motor_env import *; from dc_motor_env import ResidualLQRDCMotorEnv, build_sim_profile_env_kwargs
m=SAC.load(R+"/python_td3_experiments/outputs/residual_sac_lqr_hardware12v_loaded_10seeds_20260723/seed_04/sac_model.zip",device="cpu")
lib=dict(get_condition_library()); kw=build_sim_profile_env_kwargs("hardware_12v","loaded"); rows=[]
for dt,delay in((.001,0),(.01,0),(.01,1)):
    for arm,c in(("A",0.),("B",.83),("C",None)):
        for seed in range(3):
            k=dict(kw); k.update(control_dt=dt); e=ResidualLQRDCMotorEnv(condition=lib["nominal"],scenario_name="step_load_disturbance",training_mode=False,residual_voltage_limit=2.0,**k); obs,_=e.reset(seed=seed)
            if delay:
                f=e._lqr_voltage; e._mem=[f()]; 
                def g(f=f,e=e): e._mem.append(f()); return e._mem[-2]
            t=[0.];r=[e._reference(0.)];w=[0.];u=[0.];done=False; last=None
            while not done:
                a=np.array([c]) if c is not None else m.predict(obs,deterministic=True)[0]
                if delay:
                    now=f(); e._lqr_voltage=(lambda v=(last if last is not None else now): v); last=now
                obs,_,te,tr,i=e.step(a); 
                if delay: e._lqr_voltage=f
                t.append(e.t);r.append(i["reference"]);w.append(i["speed"]);u.append(i["voltage"]);done=te or tr
            t,r,w,u=map(np.array,(t,r,w,u)); s=t>3; rows.append(dict(case=f"{dt*1000:.0f} ms"+(" + delay" if delay else ""),arm=arm,IAE=np.trapezoid(abs(r-w),t),swing_sd=w[s].std(),mean=w[s].mean(),sat=(abs(u)>11.9).mean(),T=t[-1]))
d=pd.DataFrame(rows); print(d.groupby(["case","arm"])[["IAE","swing_sd","mean","sat","T"]].mean().round(2).to_string())
