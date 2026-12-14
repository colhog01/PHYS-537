# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 07:58:04 2026

@author: 12242
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


OUT=Path(__file__).resolve().parents[0]/"PHYS537_Final"
OUT.mkdir(exist_ok=True)

NAVY="#17488b"
BLUE="#2f6fb2"
CYAN="#1596a6"
ORANGE="#e4861b"
RED="#cc3433"
PURPLE="#542397"
GRAY="#6f7784"
GRID="#d9dee7"


a = 5.43 #angstrom
B = 7.619964 #eV*angstrom^2
Ry = 13.605693122994 #eV


tau_p = np.array([a/8, a/8, a/8])
tau_m = -1*tau_p

# Form Factors:
Vs3 = -0.21*Ry
Vs8 = 0.04*Ry
Vs11 = 0.08*Ry

Vs_all = {3: Vs3, 8: Vs8, 11: Vs11} # dictionary for the form factors

gc = [11, 19, 27]

def reciprocal_vectors(limit:int)->np.ndarray:
    """FCC reciprocal vectors in conventional (2pi/a) coordinates."""
    vecs=[]
    maximum = int(np.ceil(np.sqrt(limit)))
    for h in range(-maximum,maximum+1): # all integer coords
        for k in range(-maximum,maximum+ 1):
            for l in range(-maximum,maximum+ 1):
                if (h- k)%2==0 and (h-l) % 2==0 and h**2 + k**2 + l**2 <= limit: # all odd or all even coords
                    vecs.append([h,k,l])
    
    return np.array(vecs, dtype=float)


def hamiltonian(k,basis,shift=0.0): # calculate the hamiltonian based on wavevector, basis size, and optional of baseline shift
    kin_factor=B/2
    N = len(basis)
    H = np.zeros((N,N)) # initialize the hamiltonian
    
    for i in range(N): # diagonal terms
        H[i,i] = kin_factor*np.sum((k + basis[i])**2) + shift
        
        for j in range(i+1, N): # off-diagonal terms
            dg_tot = np.sum((basis[i] - basis[j])**2)
            
            if dg_tot in Vs_all:
                vs = Vs_all[dg_tot]
                H[i,j] = vs*np.cos(2*np.pi*(np.dot((basis[i] - basis[j]), tau_p))/a)
                H[j,i] = H[i,j]
    
    return H

POINTS={ # high symmetry points
    "G":np.array([0.0,0.0,0.0]),
    "X":np.array([0.0,1.0,0.0]),
    "W":np.array([0.5,1.0,0.0]),
    "K":np.array([0.75,0.75,0.0]),
    "L":np.array([0.5,0.5,0.5]),
    "U":np.array([0.25,1.0,0.25]),
}

SEGMENTS=[("L","G"),("G","X"),("X","U"),("K","G")]

def build_path(points_per_segment=121): # stocks up on all the plotting items needed, based on number of points per segment, default is the requested 121
    coordinates=[]
    distances=[]
    ticks=[0.0]
    labels=["L"]
    breaks=[]
    position=0.0
    previous_end=None
    
    for segment_index,(start_name, end_name) in enumerate(SEGMENTS):
        start=POINTS[start_name]
        end=POINTS[end_name]
        connected=segment_index==0 or start_name==previous_end
        if not connected:
            #The preceding U end point and the new K starting point are shown
            #at one conventional axis label, without connecting their bands.
            breaks.append(len(coordinates))
            labels[-1]="U,K"
        ts=np.linspace(0.0,1.0,points_per_segment, endpoint=True)
        if segment_index>0 and connected:
            ts=ts[1:]
        segment_length =np.linalg.norm(end- start)
        for t in ts:
            coordinates.append((1.0- t)*start+t* end)
            distances.append(position+t *segment_length)
        position+=segment_length
        
        ticks.append(position)
        labels.append(r"$\Gamma$"if end_name== "G" else end_name)
        previous_end=end_name
    
    return np.asarray(coordinates),np.asarray(distances), ticks, labels, breaks


def gamma_x_minimum(cutoff, shift): # find the gamma-to-x minimum
    xi=np.linspace(0.0,1.0,121)
    if shift == False:
        energies=np.array(
            [np.linalg.eigvalsh(hamiltonian([0.0,x,0.0],cutoff)) for x in xi]
        )
    else:
        energies=np.array(
            [np.linalg.eigvalsh(hamiltonian([0.0,x,0.0],cutoff,shift=2.30)) for x in xi]
        )
    index=np.argmin(energies[:, 4])
    return xi[index],energies[index,4]



def main():
    coordinates,distance, ticks, labels, breaks =build_path()
    
    fig, axs = plt.subplots (2, 3, figsize=(22, 15), dpi=300, sharey=True, facecolor="white")
    fig.suptitle(
        r"Diamond silicon: local empirical pseudopotential bands comparison",
        fontsize=22,
        color=NAVY,
        fontweight="bold",
        y=0.987,
    )
    
    max_val_diff=2.30 # how much the eigenvalues should change based on applied potential shift
    max_overlap=1.00 # expected amplitude of each eigenvector after the potential shift is applied, i.e. no change
    for row in range(2): # plot bands before and after applied shift
        for col, g in enumerate(gc):
        
            ax = axs[row, col]
            basis = reciprocal_vectors(g)
            print(f"Basis cutoff is {g}, and the size of the corresponding basis is {len(basis)}")
            evbm0 = np.linalg.eigvalsh(hamiltonian(POINTS["G"],basis))[3]
            # calculate the bands to be plotted and the direct-Gamma gap depending on if we're plotting with or without the shift
            if row == 0:
                bands=np.array([np.linalg.eigvalsh(hamiltonian(q,basis))[:8] 
                                for q in coordinates])
                evbm = evbm0
                direct_gap = np.linalg.eigvalsh(hamiltonian(POINTS["G"], basis))[4] - evbm
                shift = False
            
            elif row == 1:
                bands=np.array([np.linalg.eigvalsh(hamiltonian(q,basis,shift=2.30))[:8] 
                                for q in coordinates])
                evbm=np.linalg.eigvalsh(hamiltonian(POINTS["G"],basis,shift=2.30))[3]
                direct_gap = np.linalg.eigvalsh(hamiltonian(POINTS["G"], basis,shift=2.30))[4] - evbm
                shift = True
            
            for q in coordinates: # verifying that the eigenvalues shifted by 2.30 and the eigenvector amplitudes didn't change after the shift
                vals0,vecs0=np.linalg.eigh(hamiltonian(q,basis))
                vals1,vecs1=np.linalg.eigh(hamiltonian(q, basis,shift=2.30))
                val_diff=np.max(np.abs(vals1-vals0))
                overlap=np.max(np.abs(np.sum(vecs0.conj()*vecs1,axis=0)))
                assert np.isclose(val_diff,2.30)
                assert np.isclose(overlap,1.0)
            
            shifted=bands-evbm0 # setting the energy reference
            plot_distance=distance.copy()
            plot_shifted=shifted.copy()
            for offset,break_index in enumerate(breaks):
                insert_at=break_index+offset
                plot_distance=np.insert(plot_distance,insert_at,np.nan)
                plot_shifted=np.insert(
                plot_shifted,insert_at, np.full(8,np.nan),axis=0
                )
            xi_min,ec_min=gamma_x_minimum(basis, shift) # finds the min coordinate for the gamma-to-x gap
            gap=ec_min- evbm # path sampled gamma-to-x gap
            plot_vbm = evbm - evbm0 # ensures the vbm is at the arbitrry energy zero
            
            for band in range(4):
                ax.plot(plot_distance,plot_shifted[:, band],color=BLUE,linewidth=2.4)
            for band in range(4,8):
                ax.plot(plot_distance,plot_shifted[:, band],color=ORANGE,linewidth=2.25)
            
            for tick in ticks:
                ax.axvline(tick, color="#a8afba",linewidth=0.8,zorder=0)
            ax.axhline(plot_vbm, color=GRAY,linewidth=1.1)
            ax.axhspan(plot_vbm, plot_vbm + gap,color="#f4d77d",alpha=0.20,zorder=-2)
            
            gx_start=ticks[1]
            gx_length=np.linalg.norm(POINTS["X"]-POINTS["G"])
            x_marker=gx_start+xi_min* gx_length
            ax.scatter([gx_start],[plot_vbm],s=65,color=CYAN,edgecolor="white", zorder=6)
            ax.scatter([x_marker],[plot_vbm + gap],s=75,color=RED,edgecolor="white",zorder=6)
            
            ax.set_title(f"{f"Original" if row == 0 else f"Shifted"}, $g_c = {g}$ (Size: {len(basis)})", fontsize=13, 
                         color=NAVY, fontweight="bold")
            ax.set_xlim(distance[0],distance[-1])
            ax.set_ylim(-14.0, 8.0)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels,fontsize=11)
            ax.grid(axis="y", color=GRID,linewidth=0.75)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(1.4)
            ax.spines["bottom"].set_linewidth(1.4)
            
            if col == 0:
                ax.set_ylabel(r"$E-E_{\mathrm{VBM}}$(eV)",fontsize=13)
        
            info = (
                f"Basis cutoff: {g}\n"
                f"Indirect Gap: {gap:.3f} eV\n"
                f"Minimum position: {xi_min:.3f} $\Gamma X$\n"
                f"Direct $\\Gamma$ Gap: {direct_gap:.3f} eV"
            )
            
            ax.text(0.05, 0.05, info, transform=ax.transAxes, fontsize=10.5, 
                    bbox=dict(facecolor="white", alpha=0.8, 
                              boxstyle="round,pad=0.5")
            )
    
    
    plt.tight_layout(rect=[0,0,1,0.94])
    output=OUT/ "pseudopotential_si-high-symmetry-bands-600dpi.png"
    fig.savefig(output,dpi=600)
    print(f"saved: {output}")
    print(f"\nRESIDUALS:\nmax eigval deviation: {max_val_diff:.3e} eV\nmax eigvec overlap overlap: {max_overlap:.3e}")

if __name__ =="__main__":
    main()




































