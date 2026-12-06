"""Positive semidefiniteness in input-specific correlation units."""
import numpy as np
from scipy.linalg import eigh

def smallest(edges,scale,check=False):
    nodes=int((1+np.sqrt(1+8*len(edges)))/2)
    c=np.eye(nodes,dtype=np.float64)
    I,J=np.triu_indices(nodes,1)
    values=edges.astype(np.float64)
    if scale=="inverse_Fisher":
        values=np.tanh(values)
    c[I,J]=values
    c[J,I]=values
    ev=float(eigh(c,subset_by_index=[0,0],eigvals_only=True,check_finite=False)[0])
    if check:
        np.testing.assert_allclose(ev,np.linalg.eigvalsh(c)[0],atol=2e-11,rtol=0)
    return ev
