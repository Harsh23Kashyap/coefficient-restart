"""Original-space least-squares and trace checks; no runner import."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent

def main():
    d=np.load(ROOT/'analysis/study.npz')
    assert d['trace'].shape==(3,3,4,121,6,128)
    assert np.isfinite(d['trace']).all() and d['trace'].min()>=0
    max_trace=0.;max_oracle=0.;total_kkt=0
    v=d['test']
    for si in range(3):
        w=d['dictionary'][si]
        # Independent original-space QR/SVD least-squares support enumeration.
        best=np.full(128,np.inf)
        for mask in range(64):
            indices=[i for i in range(6) if mask&(1<<i)]
            h=np.zeros((6,128))
            if indices:h[indices]=np.linalg.lstsq(w[:,indices],v,rcond=None)[0]
            residual=w@h-v;gradient=w.T@residual
            valid=(h.min(axis=0)>=-1e-9)&(gradient.min(axis=0)>=-1e-8)
            value=np.sum(residual**2,axis=0)
            best=np.where(valid&(value<best),value,best)
        assert np.isfinite(best).all()
        max_oracle=max(max_oracle,float(np.max(np.abs(best-d['reference_loss'][si]))))
        np.testing.assert_allclose(best,d['reference_loss'][si],rtol=1e-8,atol=1e-8)
        rh=d['reference_h'][si];grad=w.T@(w@rh-v)
        assert rh.min()>=-1e-9 and grad.min()>=-1e-8
        assert np.max(np.abs(rh*grad))<1e-7
        for qi in range(3):
            for mi in range(4):
                trace=d['trace'][si,qi,mi]
                # Pixel-space reconstruction independent of saved objective arrays.
                loss=np.array([np.sum((w@h-v)**2,axis=0) for h in trace])
                max_trace=max(max_trace,float(np.max(np.abs(loss-d['loss'][si,qi,mi]))))
                np.testing.assert_allclose(loss,d['loss'][si,qi,mi],rtol=1e-8,atol=1e-8)
                assert np.max(np.diff(loss,axis=0))<1e-9,(si,qi,mi)
                assert np.min(loss-best)>-1e-8
                if mi==0:
                    zeros=d['quantized'][si,qi]==0
                    assert np.all(trace[:,zeros]==0)
                if mi!=1:np.testing.assert_array_equal(trace[0],d['quantized'][si,qi])
                finalgrad=w.T@(w@trace[-1]-v)
                total_kkt+=int(np.sum(np.max(np.abs(np.minimum(trace[-1],finalgrad)),axis=0)<1e-5))
    e=(d['loss'][:,:,:,-1,:]-d['reference_loss'][:,None,None,:])/d['norm']
    delta=e[:,1:,1,:]-e[:,1:,2,:]
    summary=json.loads((ROOT/'analysis/summary.json').read_text())
    assert abs(summary['primary_mean_normalized_excess_decrease']-delta.mean())<1e-12
    assert summary['candidate_wins']==int((delta>1e-8).sum())
    assert summary['candidate_losses']==int((delta<-1e-8).sum())
    report=dict(passed=True,reference_pairs=384,traces_checked=4608,states_checked=557568,max_trace_absolute_error=max_trace,max_reference_absolute_error=max_oracle,final_traces_meeting_projected_kkt_1e_5=total_kkt,scope='Independent original-space support enumeration, all saved objective traces and primary counts. Does not prove generalization or joint NMF global optimality.')
    (ROOT/'analysis/check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
