"""Standard randomized LHS using original MATLAB DOE bounds."""
from pathlib import Path
import re
import numpy as np
from scipy.stats import qmc
FEATURES=['VolumeFraction','HeatFlux','Height','Time','InletTemperature','AmbientTemperature','ConvectionCoefficient']
HERE=Path(__file__).resolve().parent
s=(HERE/'original_lhs_reference.m').read_text()
LOW,HIGH=[np.fromstring(re.search(rf'{name}\s*=\s*\[([^]]+)\]',s)[1].replace(',',' '),sep=' ') for name in ('lowerBound','upperBound')]
def lhs(n,seed,excluded=None):
    u=qmc.LatinHypercube(d=7,scramble=True,seed=seed).random(n)
    assert np.all(np.sort(np.floor(u*n).astype(int),axis=0)==np.arange(n)[:,None])
    x=qmc.scale(u,LOW,HIGH)
    assert np.all((x>=LOW)&(x<=HIGH)) and len(np.unique(x,axis=0))==n
    if excluded is not None:
        keys={tuple(z) for z in np.round((excluded-LOW)/(HIGH-LOW),12)}
        if any(tuple(z) in keys for z in np.round(u,12)): raise ValueError('Duplicate original configuration; use documented replacement seed')
    return x
