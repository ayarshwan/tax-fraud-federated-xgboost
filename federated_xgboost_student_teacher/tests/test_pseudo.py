import numpy as np
from taxsyn_fl.pseudo import corrected_pseudo_target, em_anchor

def test_em_anchor_only_overwrites_audits():
    m=np.array([.2,.3,.4]); a=np.array([1,0,1],bool); y=np.array([1,0,0])
    z=em_anchor(m,a,y)
    assert np.allclose(z,[1,.3,0])

def test_corrected_targets_bounded():
    m=np.array([.2,.3,.4]); a=np.array([1,0,1],bool); y=np.array([1,0,0]); p=np.array([.01,.01,.01])
    z=corrected_pseudo_target(m,a,y,p,alpha=.05)
    assert ((z>=0)&(z<=1)).all()
