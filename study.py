"""Fixed-dictionary inference after a simulated coefficient serialization step."""
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SEEDS=[11,29,47]
LEVELS=[0,3,15]
METHODS=['mu','epsilon_mu','one_pg_mu','pg']

def infer(h,g,a):
    return h*a/np.maximum(g@h,1e-12)

def oracle(w,v):
    g=w.T@w;a=w.T@v
    best=np.full(v.shape[1],np.inf);chosen=np.zeros((6,v.shape[1]))
    for bits in range(64):
        active=[i for i in range(6) if bits>>i&1]
        h=np.zeros_like(chosen)
        if active:
            h[active]=np.linalg.solve(g[np.ix_(active,active)],a[active])
        gradient=g@h-a
        valid=(h.min(axis=0)>=-1e-9)&(gradient.min(axis=0)>=-1e-8)
        h=np.maximum(h,0)
        loss=np.sum((w@h-v)**2,axis=0)
        use=valid&(loss<best)
        best[use]=loss[use];chosen[:,use]=h[:,use]
    assert np.isfinite(best).all()
    return chosen,best

def main():
    inputs=json.loads((ROOT/'data/inputs.json').read_text())
    train=np.array([x['pixels'] for x in inputs['training']],dtype=np.float64).T/16
    test=np.array([x['pixels'] for x in inputs['test']],dtype=np.float64).T/16
    norm=np.sum(test**2,axis=0)
    assert np.all(norm>0)
    ws=[];all_trace=[];all_loss=[];refs=[];ref_losses=[];starts=[];timings=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        w=rng.uniform(.1,1,(64,6));h=rng.uniform(.1,1,(6,512))
        for _ in range(120):
            h*= (w.T@train)/np.maximum((w.T@w)@h,1e-12)
            w*= (train@h.T)/np.maximum(w@(h@h.T),1e-12)
            scale=np.linalg.norm(w,axis=0);w/=scale;h*=scale[:,None]
        ws.append(w.copy());g=w.T@w;a=w.T@test;lip=np.linalg.eigvalsh(g)[-1]
        warm=np.ones((6,128))
        for _ in range(40):warm=infer(warm,g,a)
        ref,ref_loss=oracle(w,test);refs.append(ref);ref_losses.append(ref_loss)
        qtraces=[];qloss=[];qstarts=[];qtimes=[]
        for levels in LEVELS:
            maximum=np.max(warm,axis=0)
            q=warm.copy() if levels==0 else np.floor(warm/maximum*levels+.5)/levels*maximum
            qstarts.append(q.copy());traces=[];losses=[];times=[]
            for method in METHODS:
                t=time.perf_counter();cur=q.copy()
                if method=='epsilon_mu':
                    cur=np.where(cur==0,np.maximum(maximum*1e-4,1e-12),cur)
                trace=[cur.copy()]
                for step in range(120):
                    if method=='pg' or (method=='one_pg_mu' and step==0):
                        cur=np.maximum(0,cur-(g@cur-a)/lip)
                    else:cur=infer(cur,g,a)
                    trace.append(cur.copy())
                times.append(time.perf_counter()-t)
                trace=np.array(trace)
                loss=np.sum((w@trace-test)**2,axis=1)
                traces.append(trace);losses.append(loss)
            qtraces.append(traces);qloss.append(losses);qtimes.append(times)
        all_trace.append(qtraces);all_loss.append(qloss);starts.append(qstarts);timings.append(qtimes)
    arrays=dict(dictionary=np.array(ws),trace=np.array(all_trace),loss=np.array(all_loss),reference_h=np.array(refs),reference_loss=np.array(ref_losses),quantized=np.array(starts),test=test,norm=norm)
    np.savez_compressed(ROOT/'analysis/study.npz',**arrays)
    loss=arrays['loss'];ref=arrays['reference_loss']
    excess=(loss[:,:,:,-1,:]-ref[:,None,None,:])/norm
    diff=excess[:,1:,1,:]-excess[:,1:,2,:]
    summary=dict(cases=1152,quantized_primary_cases=768,traces=4608,dense_gram_updates_per_arm=120,primary_mean_normalized_excess_decrease=float(diff.mean()),candidate_wins=int((diff>1e-8).sum()),candidate_losses=int((diff<-1e-8).sum()),candidate_ties=int((np.abs(diff)<=1e-8).sum()),groups=[],method_order=METHODS,interpretation='Finite fixed-dictionary reconstruction sample, not classification, novel optimization or full paper reproduction.')
    for si,seed in enumerate(SEEDS):
        for qi,level in enumerate(LEVELS):
            delta=excess[si,qi,1]-excess[si,qi,2]
            summary['groups'].append(dict(seed=seed,quantization_levels=level,mean_excess={m:float(excess[si,qi,mi].mean()) for mi,m in enumerate(METHODS)},candidate_vs_epsilon_decrease=float(delta.mean()),wins=int((delta>1e-8).sum()),losses=int((delta<-1e-8).sum()),ties=int((np.abs(delta)<=1e-8).sum()),quantized_zeros=int((arrays['quantized'][si,qi]==0).sum())))
    (ROOT/'analysis/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (ROOT/'analysis/timing.json').write_text(json.dumps(dict(seconds=timings,seeds=SEEDS,levels=LEVELS,methods=METHODS,scope='Descriptive local wall time; not equal FLOPs or hardware energy'),indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2))

if __name__=='__main__':main()
