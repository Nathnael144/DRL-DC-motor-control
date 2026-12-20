"""Listen only: current-sensor zero and noise at rest (no voltage command is sent)."""
import sys,time,serial,numpy as np
p=sys.argv[1]; secs=float(sys.argv[2]); s=serial.Serial(p,115200,timeout=.2); t0=time.time(); L=[]
while time.time()-t0<secs+2.5: L.append(s.readline().decode("ascii","replace").strip())
s.write(b"STOP\n"); s.close()
d=[l.split(",") for l in L if l.startswith("DATA") and len(l.split(","))==9]
i=np.array([float(x[4]) for x in d]); f=sum(x[6]=="1" for x in d)
z=[l for l in L if "zero" in l]; b=np.array([i[k:k+100].mean() for k in range(0,len(i)-99,100)])
print(z[-1:] , f"n={len(i)} mean {i.mean():+.3f} sd {i.std():.3f} min {i.min():+.2f} max {i.max():+.2f} A, |i|>0.5 A: {(abs(i)>.5).sum()}, fault flags {f}, 1 s means {b.round(3)}")
