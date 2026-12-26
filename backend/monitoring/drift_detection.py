"""Pure-Python, one-dimensional drift statistics; no SciPy/native imports."""
import math
import os
from bisect import bisect_right

PSI_THRESHOLDS={"MEDIUM":float(os.getenv("PSI_MEDIUM_THRESHOLD",.10)),"HIGH":float(os.getenv("PSI_HIGH_THRESHOLD",.25)),"CRITICAL":float(os.getenv("PSI_CRITICAL_THRESHOLD",.50))}

def _quantile(sorted_values, q):
    pos=(len(sorted_values)-1)*q; lo=int(pos); hi=min(lo+1,len(sorted_values)-1); frac=pos-lo
    return sorted_values[lo]*(1-frac)+sorted_values[hi]*frac

def psi(expected, actual, bins=10):
    e=[float(x) for x in expected]; a=[float(x) for x in actual]
    if not e or not a: return 0.0
    if bins<1: raise ValueError("bins must be positive")
    ordered=sorted(e); edges=sorted(set(_quantile(ordered,i/bins) for i in range(bins+1)))
    if len(edges)==1:
        pad=max(abs(edges[0])*1e-9,1e-9); edges=[edges[0]-pad,edges[0]+pad]
    count=len(edges)-1; eh=[0]*count; ah=[0]*count
    for x in e: eh[min(max(bisect_right(edges,x)-1,0),count-1)]+=1
    for x in a: ah[min(max(bisect_right(edges,x)-1,0),count-1)]+=1
    total=0.0; eps=1e-6
    for ec,ac in zip(eh,ah):
        ep=max(ec/len(e),eps); ap=max(ac/len(a),eps); total+=(ap-ep)*math.log(ap/ep)
    return total

def _ks_2sample(expected,actual):
    e=sorted(float(x) for x in expected); a=sorted(float(x) for x in actual)
    i=j=0; d=0.0
    while i<len(e) or j<len(a):
        x=min(e[i] if i<len(e) else math.inf,a[j] if j<len(a) else math.inf)
        while i<len(e) and e[i]<=x: i+=1
        while j<len(a) and a[j]<=x: j+=1
        d=max(d,abs(i/len(e)-j/len(a)))
    ne=len(e)*len(a)/(len(e)+len(a)); lam=(math.sqrt(ne)+.12+.11/math.sqrt(ne))*d
    # Kolmogorov asymptotic survival probability; accurate for ordinary monitoring windows.
    p=2*sum((1 if k%2 else -1)*math.exp(-2*k*k*lam*lam) for k in range(1,101)) if lam else 1.0
    return d,max(0.0,min(1.0,p))

def _wasserstein_1d(expected,actual):
    e=sorted(float(x) for x in expected); a=sorted(float(x) for x in actual)
    points=sorted(set(e+a)); i=j=0; distance=0.0; previous=points[0]
    for x in points:
        distance+=(x-previous)*abs(i/len(e)-j/len(a))
        while i<len(e) and e[i]<=x: i+=1
        while j<len(a) and a[j]<=x: j+=1
        previous=x
    return distance

def _gamma_q(a,x):
    """Regularized upper incomplete gamma Q(a,x), for chi-square survival p-values."""
    if x<=0: return 1.0
    gln=math.lgamma(a); tiny=1e-300
    if x<a+1:
        ap=a; term=total=1/a
        for _ in range(10000):
            ap+=1; term*=x/ap; total+=term
            if abs(term)<abs(total)*1e-14: break
        p=total*math.exp(-x+a*math.log(x)-gln)
        return max(0.0,min(1.0,1-p))
    b=x+1-a; c=1/tiny; d=1/max(abs(b),tiny)*(1 if b>=0 else -1); h=d
    for i in range(1,10000):
        an=-i*(i-a); b+=2; d=an*d+b
        if abs(d)<tiny: d=tiny
        c=b+an/c
        if abs(c)<tiny: c=tiny
        d=1/d; delta=d*c; h*=delta
        if abs(delta-1)<1e-14: break
    return max(0.0,min(1.0,math.exp(-x+a*math.log(x)-gln)*h))

def numeric_drift(expected, actual, name):
    e=[float(x) for x in expected]; a=[float(x) for x in actual]
    if not e or not a: return {"feature":name,"psi":0,"ks_statistic":0,"ks_pvalue":1,"wasserstein":0,"severity":"LOW"}
    kstat,kp=_ks_2sample(e,a); p=psi(e,a); w=_wasserstein_1d(e,a)
    severity="CRITICAL" if p>=PSI_THRESHOLDS["CRITICAL"] else "HIGH" if p>=PSI_THRESHOLDS["HIGH"] else "MEDIUM" if p>=PSI_THRESHOLDS["MEDIUM"] else "LOW"
    return {"feature":name,"psi":round(p,5),"ks_statistic":round(kstat,5),"ks_pvalue":round(kp,6),"wasserstein":round(w,5),"severity":severity,"method":"PSI + KS + Wasserstein (pure Python)"}

def categorical_drift(expected,actual,name):
    e=list(map(str,expected)); a=list(map(str,actual)); keys=sorted(set(e)|set(a)); n=len(e); m=len(a)
    if not n or not m: return {"feature":name,"chi_square":0,"p_value":1,"max_frequency_delta":0,"severity":"LOW","method":"Chi-square + frequency comparison (pure Python)"}
    statistic=0.0; delta=0.0
    for key in keys:
        ec=e.count(key); ac=a.count(key); exp=ec*m/n
        if exp>0: statistic+=(ac-exp)**2/exp
        elif ac: statistic+=math.inf
        delta=max(delta,abs(ec/n-ac/m))
    p=_gamma_q(max(len(keys)-1,1)/2,statistic/2) if math.isfinite(statistic) and len(keys)>1 else (0.0 if not math.isfinite(statistic) else 1.0)
    severity="HIGH" if p<.001 and delta>.2 else "MEDIUM" if p<.05 and delta>.1 else "LOW"
    return {"feature":name,"chi_square":round(statistic,5) if math.isfinite(statistic) else None,"p_value":round(p,6),"max_frequency_delta":round(delta,5),"severity":severity,"method":"Chi-square + frequency comparison (pure Python)"}

def compare_frame(reference,current):
    out=[]
    for name,ref in reference.items():
        cur=current.get(name,[])
        if not cur or not ref: continue
        try: out.append(numeric_drift(ref,cur,name))
        except (ValueError,TypeError): out.append(categorical_drift(ref,cur,name))
    return out
