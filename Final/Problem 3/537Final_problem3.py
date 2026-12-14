# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 17:13:50 2026

@author: 12242
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[0]/"PHYS537_Final"
OUT.mkdir(exist_ok=True)

# Updated Harrison on-site energies and diamond nearest-neighbor distance.
EPS_S=-14.79
EPS_P=-7.59
D_NN=2.35 # angstrom
A=4.0 *D_NN/np.sqrt(3.0)
HBAR2_OVER_M=7.619964 # eVangstrom^2
LAMBDA = 0.044/1.5 # eV, SOC coupling constant

# Harrison universal coefficients.
ETA_SS_SIGMA=-1.40
ETA_SP_SIGMA=1.84
ETA_PP_SIGMA=3.24
ETA_PP_PI=-0.81
EPS_SSTAR=-3.21

# Harrison hopping parameters
SCALE=HBAR2_OVER_M/D_NN**2
VSS=ETA_SS_SIGMA*SCALE
VSP=ETA_SP_SIGMA*SCALE
VPPS=ETA_PP_SIGMA*SCALE
VPPP=ETA_PP_PI*SCALE
VSTAR_P=2.94

NAVY="#184989"
BLUE="#3674b8"
CYAN="#1596a6"
GREEN="#0d8467"
ORANGE="#e5891c"
RED="#cd3330"
PURPLE="#532397"
GRAY="#767e8c"
GRID="#d7dce4"

# nearest-neighbors
DELTAS = (A/4)*np.array([
    [1,1,1],
    [1,-1,-1],
    [-1,1,-1],
    [-1,-1,1]
    ])

def t(u): # intersite block for calculating T(k) 
    h = np.zeros(((len(u)+1), (len(u)+1)),dtype=complex) # initializing the intersite block
    
    # hopping energies
    tsp = VSP*u
    tps = -VSP*u.reshape(3,1)
    tpp = VPPP*np.eye(3) + (VPPS - VPPP)*np.outer(u,u)
    
    # placing the hopping energies into the matrix
    h[0,0] = VSS
    h[0,1:] = tsp
    h[1:,0] = tps.flatten()
    h[1:,1:] = tpp 
    return h

def T(k): # intersite hopping sum
    T = np.zeros((4, 4),dtype=complex)
    
    for d in DELTAS:
        u = d/np.linalg.norm(d) # unit bond vector
        exponent = 1j*np.dot(k,d) # phase
        T = T + t(u)*np.exp(exponent) # the hopping actual sum
    
    return T

def hamiltonian(q):
    """Return the 10x10 Bloch Hamiltonian at q in units of 2pi/a. Spin Excluded"""
    k=(2.0 *np.pi/A)*np.asarray(q,dtype=float)
    hopping=np.zeros((5,5),dtype=complex)
    # calculate hopping component for each nearest-neighbor    
    for delta in DELTAS:
        l,m,n = delta/D_NN
        direction=np.array([l,m,n])
        phase=np.exp(1j*np.dot(k,delta))
        
        hopping[0,0]+=VSS* phase
        for index,cosine in enumerate(direction,start=1):
            hopping[0,index]+=cosine*VSP* phase
            hopping[index,0]-=cosine*VSP* phase
            hopping[4,index]+=cosine*VSTAR_P*phase
            hopping[index,4]-=cosine*VSTAR_P*phase
            
        for alpha in range(3):
            for beta in range(3):
                element=(VPPS- VPPP) *direction[alpha]* direction[beta]
                if alpha==beta:
                    element+=VPPP
                hopping[alpha+1,beta+ 1] +=element*phase
    # on-site block
    onsite=np.diag([EPS_S,EPS_P,EPS_P,EPS_P,EPS_SSTAR])
    return np.block(
    [[onsite,hopping],[hopping.conj().T, onsite]]
    )


def explicit_spin_hamiltonian(q):
    """Return the 20x20 Bloch Hamiltonian at q in units of 2pi/a. Spin Included"""
    H10 = hamiltonian(q)
    base = np.kron(H10, np.eye(2)) # size up the 10x10 hamiltonian
    pauli = np.array([ # pauli spin matrices
        [[0,1],[1,0]],
        [[0,-1j],[1j,0]],
        [[1,0],[0,-1]]
    ])
    # orbital angular momentum matrices
    Lx = np.array([[0,0,0],[0,0,-1j],[0,1j,0]], dtype=complex)
    Ly = np.array([[0,0,1j],[0,0,0],[-1j,0,0]], dtype=complex)
    Lz = np.array([[0,-1j,0],[1j,0,0],[0,0,0]], dtype=complex)
    
    # calculating the spin-orbit coupled component of the hamiltonian
    L_orbitals = []
    for L in (Lx,Ly,Lz):
        L10 = np.zeros((10,10),dtype=complex)
        for site in (0,5):
            p_index = np.arange(site+1,site+4)
            L10[np.ix_(p_index,p_index)] = L
        L_orbitals.append(L10)
    
    for L10,sigma in zip(L_orbitals,pauli):
        base += (LAMBDA/2)*np.kron(L10,sigma) # add SOC part to the resized 10x10 hamiltonian
    
    return base


def main():
    
    ### plotting the eight bands
    s=np.linspace(0.0,1.0,801) # space over which the calcultion takes place, values for s
    # for x in s: # calculate and allocate the bands
    #     spinless_bands.append(np.linalg.eigvalsh(hamiltonian([x,0.0,0.0])))
    #     spinfull_bands.append(np.linalg.eigvalsh(explicit_spin_hamiltonian([x,0.0,0.0])))
    spinless_bands = np.array([np.linalg.eigvalsh(hamiltonian([x,0.0,0.0])) for x in s])
    spinfull_bands = np.array([np.linalg.eigvalsh(explicit_spin_hamiltonian([x,0.0,0.0])) for x in s])
    
    spinless_e4_gamma = spinless_bands[0][3] # take E4 to be valence reference
    spinfull_e4_gamma = spinfull_bands[0][7] # E4 in spinfull case is the 7th index due to spin
    spinless_shifted = spinless_bands - spinless_e4_gamma # applying the reference
    spinfull_shifted = spinfull_bands - spinfull_e4_gamma
    
    # minimization of E_5
    spinless_e5_min_s = s[np.argmin(spinless_shifted[:,4])]
    spinfull_e5_min_s = s[np.argmin(spinfull_shifted[:,8])]
    spinless_cbm = spinless_shifted[np.argmin(spinless_shifted[:,4]),4]
    spinfull_cbm = spinfull_shifted[np.argmin(spinfull_shifted[:,8]),8]
    
    # indirect gamma-to-delta gaps
    spinless_indirect_gap = spinless_cbm
    spinfull_indirect_gap = spinfull_cbm
    # direct gamma gaps
    spinless_direct_gap = spinless_shifted[0,4] - spinless_shifted[0,3]
    spinfull_direct_gap = spinfull_shifted[0,8] - spinfull_shifted[0,7]
    
    # plotting
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(15,8),sharey=True)
    fig.suptitle(
        r"Diamond silicon: spinless and explicit spin with $s,p_x,p_y,p_z,s^*$ orbital basis",
        fontsize=16,color=NAVY, fontweight="bold",y=0.975,
    )
    for i in range(10):
        color = NAVY if i<4 else (ORANGE if i<8 else PURPLE)
        ax1.plot(s,spinless_shifted[:,i],color=color,linewidth=1,label=f"Spinless Band {i+1}" if i<5 else "")
    for i in range(20):
        color = NAVY if i<8 else (ORANGE if i<16 else PURPLE)
        ax2.plot(s,spinfull_shifted[:,i],color=color,linewidth=1,label=f"Spinfull Band {i+1}" if i<9 else "")
    
    
    def degeneracy(energy): # calculates the degeneracy of each band for labeling on the plots
        energy = np.round(energy,2)
        uniques,counts=np.unique(energy,return_counts=True)
        labels=[]
        for val, count in zip(uniques,counts):
            if count>1:
                labels.append(f"{val:.2f} eV, degeneracy={count}")
            else:
                labels.append(f"{val:.2f} eV, no degeneracy")
        return "\n".join(labels)
    
    # output the degeneracies
    spinless_deg_gamma = degeneracy(spinless_shifted[0])
    spinfull_deg_gamma = degeneracy(spinfull_shifted[0])
    
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-15.0, 16.0)
    ax1.set_xticks([0.0,1.0], [r"$\Gamma$","X"],fontsize=15)
    ax1.set_ylabel("Energy (eV)",fontsize=13)
    ax1.set_xlabel(r"Wavevector $\mathbf{k}=(2\pi/a)(s,0,0)$", fontsize=12)
    ax1.grid(True, color=GRID,linewidth=0.8)
    ax1.legend(loc='upper right',fontsize=8)
    ax1.axvline(0.0, color="#9aa2af",linewidth=1.0)
    ax1.axvline(1.0, color="#9aa2af",linewidth=1.0)
    ax1.text(0.02,-13.0,f"Degeneracies at $\\Gamma$:\n{spinless_deg_gamma}",fontsize=8,bbox=dict(facecolor='white',alpha=0.7,edgecolor='gray'))
    
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xticks([0.0,1.0], [r"$\Gamma$","X"],fontsize=15)
    ax2.set_ylabel("Energy (eV)",fontsize=13)
    ax2.set_xlabel(r"Wavevector $\mathbf{k}=(2\pi/a)(s,0,0)$", fontsize=12)
    ax2.grid(True, color=GRID,linewidth=0.8)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.axvline(0.0, color="#9aa2af",linewidth=1.0)
    ax2.axvline(1.0, color="#9aa2af",linewidth=1.0)
    ax2.text(0.02,-13.0,f"Degeneracies at $\\Gamma$: \n{spinfull_deg_gamma}",fontsize=8,bbox=dict(facecolor='white',alpha=0.7,edgecolor='gray'))
    
    # report the min position, direct gamma gaps, and gamma-to-delta gaps on the plot itself
    summary = (
        "Gap Data\n"
        "[Spinless]\n"
        f"CBM: s = {spinless_e5_min_s:.4f}\n"
        f"$\\Gamma$-$\\Delta$ Gap: {spinless_indirect_gap:.4f} eV\n"
        f"Direct $\\Gamma$ Gap: {spinless_direct_gap:.4f} eV\n\n"
        "[Spin-Included]\n"
        f"CBM: s = {spinfull_e5_min_s:.4f}\n"
        f"$\\Gamma$-$\\Delta$ Gap: {spinfull_indirect_gap:.4f} eV\n"
        f"Direct $\\Gamma$ Gap: {spinfull_direct_gap:.4f} eV"
    )
    boxprops = dict(boxstyle='round',facecolor='white',alpha=0.3,edgecolor='gray')
    fig.text(0.5,0.01,summary, ha='center',va='top',fontsize=11,fontweight='semibold',bbox=boxprops)
    plt.subplots_adjust(bottom=0.18,top=0.88,wspace=0.15)
    fig.savefig(
        OUT/"explicit_spin_si-diamond-sp3sstar-gamma-x-band-comparison-600dpi.png",
        dpi=600,bbox_inches='tight'
    )
    
    # plot to observe the splitting with a more precise visual
    fig1, ax = plt.subplots(1,1,figsize=(7,7),dpi=600)
    fig1.suptitle("Diamond silicon: spin-orbit splitting",fontsize=16,color=NAVY, fontweight="bold",y=0.975)
    for i in range(10):
        ax.plot(s,spinless_shifted[:,i], color=GRAY,linestyle="--",linewidth=1.5,label='Spinless' if i==3 else '')
    for i in range(20):
        ax.plot(s,spinfull_shifted[:,i],color=RED if i in [3,7] else NAVY,linewidth=2,label='Spin-Included' if i==7 else "")
    ax.set_xlim(0.0,0.2)
    ax.set_ylim(-1.5,0.5)
    ax.set_xticks([0.0,0.2],[r"$\Gamma$","s=0.2"], fontsize=10)
    ax.grid(True,color=GRID,linewidth=0.8)
    
    # calculate the splitting and compare to expected splitting, need to transform hamiltonian to angular momentum basis
    bands_gamma_spin,vecs_gamma_spin = np.linalg.eigh(explicit_spin_hamiltonian([0.0,0.0,0.0]))
    p_orbitals=[1,2,3,6,7,8]
    p_spin_idx=[2*orbital + spin for orbital in p_orbitals for spin in (0,1)]
    p_weights=np.sum(np.abs(vecs_gamma_spin[p_spin_idx,:])**2,axis=0)
    p_levels=np.sort(bands_gamma_spin[p_weights>1.0-1e-8])
    assert len(p_levels)==12, f"Expected 12 p states; found {len(p_levels)}"
    
    p_shells=p_levels.reshape(2,6)
    splitting=[]
    for shell in p_shells:
        j32_true=np.mean(shell[:2])
        j12_true=np.mean(shell[2:])
        splitting.append(np.abs(j32_true-j12_true))
    expected_split = 1.5*LAMBDA
    print(f"Expected SOC splitting: {expected_split:.6f} eV")
    for i,split in enumerate(splitting,start=1):
        print(f"p shell {i} numerical splitting: {split:.6f} eV")
    assert np.allclose(splitting,expected_split)
    
    fig1.savefig(
        OUT/"explicit_spin_si-diamond-sp3sstar-gamma-x-splitting-600dpi.png",
        dpi=600,bbox_inches='tight'
    )
    
    
if __name__=="__main__":
    main()
