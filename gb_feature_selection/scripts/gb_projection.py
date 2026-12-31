"""Single-removal diagnostic based on the static GBNRS re-division rule, not GBCFS."""
import numpy as np
from scripts.gb_baseline_compare import REFS,load_module


def projection(A,y):
    module=load_module('gbnrs',REFS/'CFS'/'GBNRS.py')
    data=np.column_stack([A,y,np.arange(len(y))])
    gb=module.GBList(data)
    minimum=int(np.ceil(len(y)*.05))
    gb.init_granular_balls(purity=1.,min_sample=minimum)
    gb.del_balls(num_data=2)
    gb.re_k_means()
    # Evaluate all fields against the same balls, including mixed balls.
    # Keep the five whose removal most lowers unweighted mean purity.
    purity=[]
    for j in range(A.shape[1]):
        balls=gb.re_division(j)
        purity.append(float(np.mean([round(ball.purity,3) for ball in balls])))
        del balls
    ranking=np.argsort(purity,kind='stable')
    return list(map(int,ranking[:5])),dict(balls=len(gb.granular_balls),minimum=minimum,
           pure=sum(b.purity==1 for b in gb.granular_balls),purity=purity)
