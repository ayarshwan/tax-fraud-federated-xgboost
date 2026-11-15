import pandas as pd
from taxsyn_fl.folds import balanced_audit_folds

def test_fold_assignment_complete_and_spreads_positives():
    df=pd.DataFrame({'client_id':['A']*12+['B']*12,'y':[1,1,1,0,0,0,0,0,0,0,0,0]*2})
    f=balanced_audit_folds(df,'client_id','y',n_folds=3,seed=1)
    assert len(f)==len(df) and (f>=0).all()
    x=df.assign(fold=f)
    for _,g in x[x.y==1].groupby('client_id'):
        assert set(g.fold)=={0,1,2}
