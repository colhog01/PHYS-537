# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 08:14:01 2026

@author: 12242
"""
### Chapter 6 problems
### insert Listing B.57: Fourteen-mterial Cohen-Bergstresser band, density-of-states, and periodic Voronoi pseudocharge atlas

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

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

# calculates the potential energy matrix local pseudopotential for a material
def potential_matrix(g_left:np.ndarray,g_right:np.ndarray,mat:Material)->np.ndarray:
    """Local pseudopotential matrix in rydbergs."""
    dq=g_left[:,None,:]- g_right[None,:, :] # difference between two reciprocal vectors
    shell=np.rint(np.sum(dq*dq,axis=2)).astype(int) # calculates the vector shell
    phase=(np.pi/4.0) *np.sum(dq, axis=2) # phase used in the geometric factors of the pseudopotential calculation
    
    # collecting a material's symmetric and antisymmetric form factors
    vs_map={3:mat.vs[0],8:mat.vs[1],11:mat.vs[2]}
    va_map={3:mat.va[0],4:mat.va[1],11:mat.va[2]}
    
    # initializing the potential matrix sym, antisym components
    vs=np.zeros_like(phase)
    va=np.zeros_like(phase)
    
    # assigns nonzero values only to the contributing shells
    for key,value in vs_map.items():
        vs[shell==key]=value
    for key,value in va_map.items():
        va[shell==key]=value
    #Atom1 is at +tau and atom 2 at -tau. This convention gives
    #V = V^Scos(q.tau) - iV^Asin(q.tau).
    return vs*np.cos(phase)-1j *va*np.sin(phase) # the pseudopotential energy matrix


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

    diff = np.max(np.abs(h-h.conj().T))
    assert diff < 1e-11, "Hamiltonian is not Hermitian"
    
    if vectors:
        e,c= np.linalg.eigh(h)
        return e*RY_TO_EV,c, gp
    return np.linalg.eigvalsh(h)* RY_TO_EV # return eigenenergies in eV

# produces a path connecting the high-symmetry points, to be used in plotting bands at each point in the path
def interpolate_path(points:list[np.ndarray],counts:list[int]):
    ks,x,ticks,labels= [], [],[0.0],[r"$L$",r"$\Gamma$",r"$X$",r"$U|K$",r"$\Gamma$"] # initialize containers and define labels
    distance=0.0
    
    # segments to be interpolated over
    segments=[
        (points[0],points[1]),
        (points[1],points[2]),
        (points[2],points[3]),
        (points[4], points[5]),
    ]
    
    # calculates values for k-space vectors along the path, ticks for the high-symmetry points
    for seg,((start,end),n) in enumerate(zip(segments,counts)):
        vals=np.linspace(0.0,1.0,n)
        length=float(np.linalg.norm(end-start))
        for idx,t in enumerate(vals):
            if seg and idx ==0:
                continue
            ks.append((1-t)*start+ t*end)
            x.append(distance +t*length)
        distance+=length
        ticks.append(distance)
    return np.asarray(ks), np.asarray(x),ticks,labels

PATH_POINTS=[
    np.array([0.5, 0.5, 0.5]),
    np.array([0.0, 0.0, 0.0]),
    np.array([1.0, 0.0, 0.0]),
    np.array([1.0, 0.25, 0.25]),
    np.array([0.75, 0.75, 0.0]), # K-point
    np.array([0.0, 0.0, 0.0]),
]


def reciprocal_mesh(n: int)->np.ndarray:
    """Uniform mesh of one primitive reciprocal parallelepiped."""
    f=(np.arange(n)+0.5)/ n-0.5
    u,v,w =np.meshgrid(f,f, f,indexing="ij")
    #Primitive reciprocal vectors for an fcc direct lattice.
    b1=np.array([-1.0,1.0,1.0])
    b2=np.array([1.0,-1.0,1.0])
    b3=np.array([1.0,1.0,-1.0])
    return (u[...,None]*b1+ v[..., None] * b2+w[...,None]* b3).reshape(-1,3)

# assigns labels to reciprocal vectors: L, Gamma, X, U, K, Delta
def classify_k(k:np.ndarray)->str:
    #Silicon-like minima lie on Delta between Gamma and X. Test this before
    #the endpoint labels so a minimum near, but not at, X remains Delta.
    ordered=np.sort(np.abs(k))
    if ordered[0]<0.12 and ordered[1]< 0.12 and 0.15<ordered[2]<0.94:
        return r"$\Delta$"
    refs={
        r"$\Gamma$":np.array([0.0, 0.0, 0.0]),
        "$X$":np.array([1.0,0.0,0.0]),
        "$L$":np.array([0.5,0.5,0.5]),
    }
    label,dist=min(((name,np.linalg.norm(k-ref)) for name,ref in refs.items()),key=lambda z:z[1])
    if dist<0.16:
        return label
    return "general $k$"


# calculates the bands and plots them for a material
def calculate_material(mat:Material, seg_intervals: list=[160,160,160,160], cutoff_comparison: bool=False ):
    kpath,xpos,ticks,labels=interpolate_path(PATH_POINTS,seg_intervals) # calculates the interpolated path points
    path_e=[hamiltonian(k,mat) for k in kpath] # energy bands at each k-point along the path
    nb=min(len(e)for e in path_e) # the number of bands for a given k-point along the path
    bands=np.asarray([e[:nb]for e in path_e]) # enforces constant number of bands along the path
    
    
    #Every band edge in the published set lies on the displayed symmetry path.
    #Searching this dense path also includes Gamma exactly, unlike the shifted
    #mesh used for the Brillouin-zone DOS integral.
    vbm_idx=int(np.argmax(bands[:, 3])) # the band index corresponding to the valence band max
    cbm_idx=int(np.argmin(bands[:, 4])) # band index corresponding to the conduction band min
    vbm=bands[vbm_idx,3] # valence band max
    cbm=bands[cbm_idx,4] # conduction band min
    gap=cbm- vbm # path-sampled gap
    if gap < 1e-4: # if path-sampled gap is sufficiently small, distinguish it as a zero-gap contact
        gap_eff = 0
    else:
        gap_eff = gap
    vbm_k,cbm_k=kpath[vbm_idx],kpath[cbm_idx] # k-vectors of vbm and cbm
    
    gamma_e=hamiltonian(np.zeros(3),mat) # gamma-point energies
    direct_gamma=gamma_e[4]-gamma_e[3] # direct E_4 - E_3 separation energy gap
    bands-=vbm # valence band max set to zero for the given material
    
    direct=abs(gap-direct_gamma)<0.12 and np.linalg.norm(cbm_k-vbm_k)<0.22
    gap_type="direct" if direct else "indirect" # categorize gap as direct if direct separation is small, or indirect if not
    cbm_label=classify_k(cbm_k) # labels the conduction band minimum
    
    if cutoff_comparison: # allows for 2 equal-sized plots on the same figure for the comparison in part d
        c=2
    else:
        c=1
    
    fig=plt.figure(figsize=(12.6, 6.8), constrained_layout=True)
    gs=fig.add_gridspec(1,c)
    ax=fig.add_subplot(gs[0,0])
    for band in range(min(10,nb)):
        color=NAVY if band <4 else RED
        ax.plot(xpos,bands[:, band], color=color,linewidth=1.25,alpha=0.92)
    for tick in ticks:
        ax.axvline(tick, color="#a8b0ba",linewidth=0.8)
    ax.axhline(0,color="black",linewidth=0.9,linestyle="--")
    ax.set_xticks(ticks,labels)
    ax.set_xlim(xpos[0],xpos[-1])
    ax.set_ylim(-13, 8)
    ax.set_ylabel(r"Energy relative to the VBM (eV)")
    ax.set_title("Cohen-Bergstresser band path, cutoff=21",color=NAVY,weight="bold",pad=10)
    ax.grid(axis="y", color=LIGHT,linewidth=0.7)
    summary1=(f"{gap_type.capitalize()} gap: {gap_eff:.2f}eV\n"
             f"CBM: {cbm_label}, {np.round(cbm_k,decimals=3)}\n"
             f"Direct $\\Gamma$ Gap: {direct_gamma:.2f} eV")
    if not cutoff_comparison: # textbox reports key values for part c
        ax.text(0.03,0.04,summary1, transform=ax.transAxes,fontsize=10.5,
            va="bottom",ha="left",
            bbox=dict(boxstyle="round,pad=0.42",facecolor="white",edgecolor=GRAY,alpha=0.96))
    if cutoff_comparison: # part d: comparison of direct separations at different cutoffs
        
        # calculate energies at points to be compared in part d
        G_e = gamma_e
        X_e = hamiltonian(np.array([1.0,0.0,0.0]),mat)
        L_e = hamiltonian(np.array([0.5,0.5,0.5]),mat)
        
        ### performs the same calculations as previously done in the above portion of this function.
        ### the difference here is that the cutoff has changed to 27 for the second plot when doing the
        ### E_5 - E_4 error comparison at different cutoffs.
        ### all variables are nearly identical in name as before, just with "27" tacked on at the end
        ### to represent the change in cutoff
        
        # key values for part d, cutoff=21
        ax.text(0.03,0.04, f"$E_5 - E_4$ Errors \n"
                f"$\\Gamma$: {G_e[5]-G_e[4]:.3} eV\n"
                f"$X$: {X_e[5]-X_e[4]:.3} eV\n"
                f"$L$: {L_e[5]-L_e[4]:.3} eV", transform=ax.transAxes,fontsize=8.5,
            va="bottom",ha="left", in_layout=False,
            bbox=dict(boxstyle="round,pad=0.42",facecolor="white",edgecolor=GRAY,alpha=0.96))
        
        path_e27=[hamiltonian(k,mat,cutoff=27) for k in kpath]
        nb27=min(len(e)for e in path_e27)
        bands27=np.asarray([e[:nb27]for e in path_e27])
        
        #Every band edge in the published set lies on the displayed symmetry path.
        #Searching this dense path also includes Gamma exactly, unlike the shifted
        
        vbm_idx27=int(np.argmax(bands27[:, 3]))
        cbm_idx27=int(np.argmin(bands27[:, 4]))
        vbm27=bands27[vbm_idx27,3]
        cbm27=bands27[cbm_idx27,4]
        gap27=cbm27- vbm27
        if gap27 < 1e-4:
            gap27_eff = 0
        else:
            gap27_eff = gap27
        vbm_k27,cbm_k27=kpath[vbm_idx27],kpath[cbm_idx27]
        
        gamma_e27=hamiltonian(np.zeros(3),mat,cutoff=27)
        direct_gamma27=gamma_e27[4]-gamma_e27[3]
        bands27-=vbm27
        
        
        #The integrated basin populations are the effective valence counts. Their
        #difference from each neutral-atom valence gives the corresponding charge.
        direct27=abs(gap27-direct_gamma27)<0.12 and np.linalg.norm(cbm_k27-vbm_k27)<0.22
        gap_type27="direct" if direct27 else "indirect"
        cbm_label27=classify_k(cbm_k27)
        
        
        axd=fig.add_subplot(gs[0,1]) # another sublot in the case of error comparison for each cutoff
        for band in range(min(10,nb27)):
            color=NAVY if band <4 else RED
            axd.plot(xpos,bands27[:, band], color=color,linewidth=1.25,alpha=0.92)
        for tick in ticks:
            axd.axvline(tick, color="#a8b0ba",linewidth=0.8)
        axd.axhline(0,color="black",linewidth=0.9,linestyle="--")
        axd.set_xticks(ticks,labels)
        axd.set_xlim(xpos[0],xpos[-1])
        axd.set_ylim(-13, 8)
        axd.set_ylabel(r"Energy relative to the VBM (eV)")
        axd.set_title("Cohen-Bergstresser band path, cutoff=$27$",color=NAVY,weight="bold",pad=10)
        axd.grid(axis="y", color=LIGHT,linewidth=0.7)
        
        G_e27 = hamiltonian(np.zeros(3),mat,cutoff=27)
        X_e27 = hamiltonian(np.array([1.0,0.0,0.0]),mat,cutoff=7)
        L_e27 = hamiltonian(np.array([0.5,0.5,0.5]),mat,cutoff=7)
        
        # key values for part d, cutoff=27
        axd.text(0.03,0.04, f"$E_5 - E_4$ Errors \n"
                f"$\\Gamma$: {G_e27[5]-G_e27[4]:.3} eV\n"
                f"$X$: {X_e27[5]-X_e27[4]:.3} eV\n"
                f"$L$: {L_e27[5]-L_e27[4]:.3} eV", transform=axd.transAxes,fontsize=8.5,
            va="bottom",ha="left", in_layout=False,
            bbox=dict(boxstyle="round,pad=0.42",facecolor="white",edgecolor=GRAY,alpha=0.96))
        
    fig.suptitle(f"{mat.name}: local empirical pseudopotential bands, {seg_intervals[0]} segs/interval",
                 fontsize=19,weight="bold",color=NAVY)
    filename=f"cohen-bergstresser-{mat.name.lower()}-bands-dos-{seg_intervals[0]}intervals-600dpi.png"
    fig.savefig(OUT /filename,dpi=600, facecolor="white")
    plt.close(fig)
    
    return{
        "material":mat.name,
        "gap_eV":gap,
        "gap_type":gap_type,
        "cbm_location": cbm_label.replace("$", "").replace("\\", ""),
        "gamma_gap_eV": direct_gamma,
        "vbm_kx":vbm_k[0],"vbm_ky": vbm_k[1], "vbm_kz":vbm_k[2],
        "cbm_kx":cbm_k[0],"cbm_ky": cbm_k[1], "cbm_kz":cbm_k[2],
    }

def main():
    results1=[]
    results2=[]
    for mat in MATERIALS:
        
        # part b,c. file names will note the 160 intervals/segment calculation
        result1=calculate_material(mat)
        results1.append(result1)
        
        # part d comparison. file names will note the 40 intervals/segment calc
        result2=calculate_material(mat,seg_intervals=[40,40,40,40],cutoff_comparison=True)
        results2.append(result2)
        
        print(mat.name, result1)
        print()
        
    # with DATA_OUT.open("w", newline="")as handle:
    #     writer=csv.DictWriter(handle, fieldnames=list(results[0]))
    #     writer.writeheader()
    #     writer.writerows(results)

if __name__=="__main__":
    main()






















































