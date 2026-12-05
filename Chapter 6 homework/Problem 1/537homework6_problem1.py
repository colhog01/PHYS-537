from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# where to put the plots
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/ "Chapter6images"
DATA_OUT=ROOT /"PythonResources"/"cohen_bergstresser_results.csv"
OUT.mkdir(exist_ok=True)

#constants
RY_TO_EV=13.605693122994
HBAR2_OVER_2M_EV_A2= 3.80998211615486

NAVY="#164784"
RED="#c53a32"
TEAL="#16877b"
GOLD="#d8941a"
GRAY="#66717f"
LIGHT="#e5eaf1"

# materials class, materials to be calculated
@dataclass(frozen=True)
class Material:
    name:str
    a:float
    vs:tuple[float,float,float]
    va:tuple[float,float,float]
    atom1:str
    atom2:str
    z1:float
    z2:float

MATERIALS=[
    Material("Si", 5.43,(-0.21, 0.04,0.08),(0,0,0),"Si(1)","Si(2)",4,4),
    Material("Ge", 5.66,(-0.23, 0.01,0.06),(0,0,0),"Ge(1)","Ge(2)",4,4),
    Material("Sn", 6.49,(-0.20, 0.00,0.04),(0,0,0),"Sn(1)","Sn(2)",4,4),
    Material("GaP", 5.44, (-0.22, 0.03, 0.07), (0.12, 0.07,0.02),"Ga","P",3,5),
    Material("GaAs", 5.64, (-0.23, 0.01, 0.06), (0.07, 0.05, 0.01), "Ga","As",3,5),
    Material("AlSb", 6.13, (-0.21, 0.02, 0.06), (0.06, 0.04, 0.02), "Al","Sb",3,5),
    Material("InP", 5.86, (-0.23, 0.01, 0.06), (0.07, 0.05,0.01),"In","P",3,5),
    Material("GaSb", 6.12, (-0.22, 0.00, 0.05), (0.06, 0.05, 0.01), "Ga","Sb",3,5),
    Material("InAs", 6.04, (-0.22, 0.00, 0.05), (0.08, 0.05, 0.03), "In","As",3,5),
    Material("InSb", 6.48, (-0.20, 0.00, 0.04), (0.06, 0.05, 0.01), "In","Sb",3,5),
    Material("ZnS", 5.41, (-0.22, 0.03, 0.07), (0.24, 0.14,0.04),"Zn","S",2,6),
    Material("ZnSe", 5.65, (-0.23, 0.01, 0.06), (0.18, 0.12, 0.03), "Zn","Se",2,6),
    Material("ZnTe", 6.07, (-0.22, 0.00, 0.05), (0.13, 0.10, 0.01), "Zn","Te",2,6),
    Material("CdTe", 6.41, (-0.20, 0.00, 0.04), (0.15, 0.09, 0.04), "Cd","Te",2,6),
]

POINTS = {
    "G": np.array([0.0,0.0,0.0]),
    "X": np.array([1.0,0.0,0.0]),
    "L": np.array([0.5,0.5,0.5]),
    "Random": np.random.uniform(0.00,1.00,3)
}

# calculates the FCC reciprocal-space vectors
def reciprocal_vectors(limit:int= 6)->np.ndarray:
    """FCC reciprocal vectors in conventional (2pi/a) coordinates."""
    vecs=[]
    for h in range(-limit,limit+1): # for loops force integer components
        for k in range(-limit,limit+ 1):
            for l in range(-limit,limit+ 1):
                if(h- k)%2==0 and(h-l) % 2==0: # forces components to be all even or all odd
                    vecs.append((h,k,l))
    return np.asarray(vecs, dtype=float)

G_ALL=reciprocal_vectors() # variable to hold all the reciprocal vectors

def potential_matrix(g_left:np.ndarray,g_right:np.ndarray,mat:Material,asym_sign=1.00)->np.ndarray:
    """Local pseudopotential matrix in rydbergs."""
    dq=g_left[:,None,:]- g_right[None,:, :]
    shell=np.rint(np.sum(dq*dq,axis=2)).astype(int)
    phase=(np.pi/4.0) *np.sum(dq, axis=2)
    vs_map={3:mat.vs[0],8:mat.vs[1],11:mat.vs[2]}
    va_map={3:mat.va[0],4:mat.va[1],11:mat.va[2]}
    vs=np.zeros_like(phase)
    va=np.zeros_like(phase)
    for key,value in vs_map.items():
        vs[shell==key]=value
    for key,value in va_map.items():
        va[shell==key]=value
    #Atom1 is at +tau and atom 2 at -tau. This convention gives
    #V = V^Scos(q.tau) - iV^Asin(q.tau).
    return vs*np.cos(phase)-1j*asym_sign*va*np.sin(phase)

# calculates the hamiltonian and returns its eigenvalues in eV for a material
def hamiltonian(k:np.ndarray, mat: Material, cutoff:int=21,vectors:bool =False):
    """Plane-wave Hamiltonian using the paper’s outer cutoff."""
    q2=np.sum((G_ALL+k) ** 2,axis=1) 
    p_mask=q2<= cutoff + 1e-10 # applies a cutoff to q vectors
    gp=G_ALL[p_mask] # cutoff used as a mask on the reciprocal vectors
    kin_factor=HBAR2_OVER_2M_EV_A2 *(2.0*np.pi/mat.a)**2 /RY_TO_EV 
    tp=kin_factor*q2[p_mask] # kinetic energy term
    h=np.diag(tp.astype(complex)) +potential_matrix(gp,gp,mat) 
    h=0.5 *(h+h.conj().T) # hamiltonian matrix, adding conj transpose provides hermitivity
    
    # Hermiticity check
    diff = np.max(np.abs(h-h.conj().T))
    assert diff < 1e-11, "Hamiltonian is not Hermitian"
    
    if vectors:
        e,c= np.linalg.eigh(h)
        return e*RY_TO_EV,c, gp
    return np.linalg.eigvalsh(h)* RY_TO_EV # return eigenenergies in eV

def hamiltonian_matrix(k:np.ndarray, mat: Material, offset=0.00, sign=1.00, vectors:bool =False):
    # exactly the same as the previous function, just returns the matrix instead of the eigenvalues
    q2=np.sum((G_ALL+k) ** 2,axis=1)
    p_mask=q2<= 21.0 +1e-10
    gp=G_ALL[p_mask]
    kin_factor=HBAR2_OVER_2M_EV_A2 *(2.0*np.pi/mat.a)**2 /RY_TO_EV
    tp=kin_factor*q2[p_mask] + offset/RY_TO_EV
    h=np.diag(tp.astype(complex)) +potential_matrix(gp,gp,mat,asym_sign=sign)
    h=0.5 *(h+h.conj().T)
     # Hermiticity check
    diff = np.max(np.abs(h-h.conj().T))
    assert diff < 1e-11, "Hamiltonian is not Hermitian"
    return h    
    
######## Part b ########
def tau(a=1): # makes tau for the material's lattice constant "a"
    t = (a/8)*np.array([1,1,1])
    return t

def V_info(q,t):
    # returns squared size of vector q, cos and sin of q-dot-tau
    q = np.asarray(q)
    q_sq = np.dot(q,q) # squared size of q
    cos = np.cos(2*np.pi*np.dot(q,t)) # 2pi included since q.t scaled by 1/(2pi)
    sin = np.sin(2*np.pi*np.dot(q,t))
    return q_sq, cos, sin

reps = { # representatives from a few different shells
        'Shell 3, (111)': np.array([1,1,1]),
        'Shell 4, (200)': np.array([2,0,0]),
        'Shell 8, (220)': np.array([2,2,0]),
        'Shell 11, (311)': np.array([3,1,1]),
}

reps_info = [] # to hold the info from V_info for each representative
for indices, vec in reps.items():
    q_sq, cos, sin = V_info(vec,tau())
    reps_info.append({
        "Shell": indices,
        "q^2": q_sq,
        "cos(q.t)": np.round(cos,6),
        "sin(q.t)": np.round(sin,6),
    })
df = pd.DataFrame(reps_info) # data table to present the V_info for each rep
display(df)
print()

# count the number of shell 4 and shell 8 k-space vectors in G_ALL, respectively
counter4 = 0 
counter8 = 0
# count the number of symmetric and antisymmetric extinctions for the shell 4 vectors
num_sym4 = 0
num_antisym4 = 0
# count the number of symmetric and antisymmetric extinctions for the shell 8 vectors
num_sym8 = 0
num_antisym8 = 0
#### Verifying symmetric extinction in shell 4 and antisymmetric extinction in shell 8
for vec in G_ALL:
    q_sq, cos, sin = V_info(vec,tau())
    if q_sq == 4:
        if np.isclose(cos,0):
            num_sym4 += 1
        elif np.isclose(sin,0):
            num_antisym4 += 1
        counter4 += 1
    if q_sq == 8:
        if np.isclose(cos,0):
            num_sym8 += 1
        elif np.isclose(sin,0):
            num_antisym8 += 1
        counter8 += 1
        
if num_sym4 == counter4:
    print("There is symmetric extinction for every vector in shell 4")
elif num_antisym4 == counter4:
    print("There is antisymmetric extinction for every vector in shell 4")
else:
    print("There is no extinction for every vector in shell 4")

if num_sym8 == counter8:
    print("There is symmetric extinction for every vector in shell 8")
elif num_antisym8 == counter8:
    print("There is antisymmetric extinction for every vector in shell 8")
else:
    print("There is no extinction for every vector in shell 8")



######## Part d ########
for label,k in POINTS.items():
    e_base = hamiltonian(k,MATERIALS[4]) # GaAs energies at k in (Gamma, X, L) without any offset or sign change
    e_offset = hamiltonian(k,MATERIALS[4],offset=2.00) # energies with 2eV offset, no sign change in antisymmetric term 
    e_rev_va_base = hamiltonian(k,MATERIALS[4],sign=-1.00) # energies with sign change in antisymmetric term, no energy offset
    e_rev_va_offset = hamiltonian(k,MATERIALS[4],offset=2.00,sign=-1.00) # energies with 2eV offset and sign change in antisymmetric term 
    
    diff_pos = np.max(np.abs((e_offset-2.00)-e_base)) # compare the shifted energies to the unshifted energies with positive antisymmetric sign
    diff_neg = np.max(np.abs((e_rev_va_offset-2.00)-e_rev_va_base)) # compare the shifted energies to the unshifted energies with negative antisymmetric sign
    diff_rev = np.max(np.abs(e_rev_va_base-e_base)) # compare the shifted energies with negative sign to the unshifted energies with positive sign
    
    print(f"{label} Point Numerical Tolerances:")
    print(f"offset without reversed Va: {diff_pos}")
    print(f"offset after reversing Va: {diff_neg}")
    print(f"reversing Va only: {diff_rev}")
    print()










































