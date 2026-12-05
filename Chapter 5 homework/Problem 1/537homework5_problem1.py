from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"Chapter5images"
OUT.mkdir(exist_ok=True)

# Updated Harrison on-site energies and diamond nearest-neighbor distance.
EPS_S=-14.79
EPS_P=-7.59
D_NN=2.35 #angstrom
A=4.0 *D_NN/np.sqrt(3.0)
HBAR2_OVER_M=7.619964 #eVangstrom^2

# Harrison universal coefficients.
ETA_SS_SIGMA=-1.40
ETA_SP_SIGMA=1.84
ETA_PP_SIGMA=3.24
ETA_PP_PI=-0.81

# Harrison hopping parameters
SCALE=HBAR2_OVER_M/D_NN**2
VSS=ETA_SS_SIGMA*SCALE
VSP=ETA_SP_SIGMA*SCALE
VPPS=ETA_PP_SIGMA*SCALE
VPPP=ETA_PP_PI*SCALE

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

def path_functions(xi): # calculates the hopping terms for the analytical solution
    """A,B,C,D for k=(2pi/a)(0,xi,0)."""
    theta=0.5* np.pi *np.asarray(xi) # phase
    
    #geometric factors
    c=np.cos(theta) 
    s=np.sin(theta)
    
    # hopping terms
    aa=4.0 *VSS*c
    bb=4.0 /np.sqrt(3.0)* VSP*s
    cc=4.0 /3.0*(VPPS+2.0* VPPP)*c
    dd=4.0 /3.0*(VPPS-VPPP)* s
    return aa,bb,cc,dd

def analytic_bands(xi): # analytical calculation of band energies
    """Four longitudinal bands and two doubly-degenerate transverse bands."""
    aa,bb,cc,dd =path_functions(xi) # hopping terms
    longitudinal=[]
    for parity in(-1.0,1.0): # calculates the longitudinal bands
        center=0.5* (EPS_S +EPS_P+parity *(aa+ cc))
        split=0.5* np.sqrt(
        (EPS_S-EPS_P+ parity *(aa-cc))**2 +4.0*bb**2
        )
        longitudinal.extend((center-split,center+ split))
    
    # calculate transverse bands
    transverse_minus =EPS_P-np.sqrt(cc**2+dd**2)
    transverse_plus =EPS_P+np.sqrt(cc**2+dd**2)
    return longitudinal,(transverse_minus,transverse_plus)

def full_hamiltonian(k): # the actual hamiltonian matrix, using onsite energies and hopping sum T(k)
    """Explicit 8x8 Bloch Hamiltonian used for numerical verification."""
    h0=np.diag([EPS_S,EPS_P,EPS_P,EPS_P]).astype(complex)
    h = np.block([[h0, T(k)], [T(k).conj().T,h0]]) # the full hamiltonian
    assert np.max(np.abs(h-h.conj().T))<1e-11, "Failed Hermiticity check" # hermiticity check
    return h


def verify(xi,longitudinal, transverse): # checks that the analytic and numeric bands are in agreement
    analytic=np.vstack( # analytic bands
        [
        longitudinal[0], longitudinal[1],longitudinal[2],longitudinal[3],
        transverse[0],transverse[0],transverse[1],transverse[1],
        ]
    ).T
    analytic.sort(axis=1)
    numeric=np.array([np.linalg.eigvalsh(full_hamiltonian((2.0*np.pi/A)*np.array([0,x,0]))) for x in xi]) # numeric bands
    error=np.max(np.abs(analytic-numeric)) # how closely the two solutions agree
    assert error<1.0e-11 # verifying that the solutions are close
    
    hopping = { # associating the hopping parameter labels and their values
        "Hopping Param": ["V_sss","V_sps","V_pps","V_ppp"],
        "Value (eV)": [VSS,VSP,VPPS,VPPP]
    }
    df_hop = pd.DataFrame(hopping) # tabulating the hopping data
    
    # analytic bands at gamma and x
    long_g,trans_g = analytic_bands(0.0)
    long_x,trans_x = analytic_bands(1.0)
    gamma_e = sorted(long_g+[trans_g[0],trans_g[0],trans_g[1],trans_g[1]])
    x_e = sorted(long_x+[trans_x[0],trans_x[0],trans_x[1],trans_x[1]])
    
    energies = { # associating band numbers with the sorted energies at G and X
        "Band Index": range(1,9),
        "Gamma Energy (eV)": gamma_e,
        "X Energy (eV)": x_e
    }
    df_e = pd.DataFrame(energies) # tabulating the energies at G and X
    
    display(df_hop)
    print()
    display(df_e)
    print()
    print(f"maximum analytic/direct diagonalization error: {error:.3e} eV")
    print(f"a = {A:.4f} angstrom, d = {D_NN:.2f} angstrom")

def main():
    
    ### plotting the eight bands
    xi=np.linspace(0.0,1.0,801) # space over which the calcultion takes place, values for xi
    longitudinal,transverse =analytic_bands(xi) # analytic bands to be plotted for the defined xi 
    verify(xi,longitudinal, transverse) # verify bands are close to the numeric bands
    bands = []
    bands = np.vstack([longitudinal[0],longitudinal[1],longitudinal[2],longitudinal[3],
                       transverse[0],transverse[0],transverse[1],transverse[1]
    ])
    
    bands.sort(axis=0) # band energies
    
    vbm = np.max(bands[3]) # valence band max
    vbm_x = xi[np.argmax(bands[3])] # value of xi for which the valence band is the max
    cbm = np.min(bands[4]) # conduction band min
    cbm_x = xi[np.argmin(bands[4])] # value of xi for which the conduction band is the min
    gap = cbm - vbm # path sampled gap
    
    
    fig=plt.figure(figsize=(12.0, 8.0), dpi=300, facecolor="white")
    fig.suptitle(
        r"Diamond silicon: eight bands from $s,p_x,p_y,p_z$ orbitals",
        fontsize=22,color=NAVY, fontweight="bold",y=0.975,
    )
    fig.text(
        0.5,0.895,
        r"Two equivalent sites $\times$ $(s,p_x,p_y,p_z)$; nearest-neighbor Harrison model",
        ha="center",fontsize=12, color=PURPLE,fontweight="bold",
    )
    
    ax=fig.add_axes([0.085,0.13,0.60,0.71])
    long_colors=(NAVY,ORANGE,BLUE,RED)
    long_labels=(
        r"$E_{-,-}^{(sp_y)}$", r"$E_{-,+}^{(sp_y)}$",
        r"$E_{+,-}^{(sp_y)}$", r"$E_{+,+}^{(sp_y)}$",
    )
    for energy,color in zip(longitudinal,long_colors):
        ax.plot(xi,energy,color=color, linewidth=3.2)
    ax.plot(xi,transverse[0],color=GREEN,linewidth=4.0)
    ax.plot(xi,transverse[1],color=PURPLE,linewidth=4.0)
    
    ax.plot(vbm_x, vbm, 'ro', markersize=8, label = 'VBM',zorder=9)
    ax.plot(cbm_x, cbm, 'mo', markersize=8, label = 'CBM',zorder=9)
    
    ax.fill_between(xi,vbm,cbm,alpha=0.2)
    
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-24.0, 2.0)
    ax.set_xticks([0.0,1.0], [r"$\Gamma$","X"],fontsize=15)
    ax.set_yticks(np.arange(-24,3,4))
    ax.tick_params(axis="y",labelsize=10)
    ax.set_ylabel("Energy(eV)",fontsize=13)
    ax.set_xlabel(r"Wavevector along $\mathbf{k}=(2\pi/a)(0,\xi,0)$", fontsize=12)
    ax.grid(axis="y", color=GRID,linewidth=0.8)
    ax.axvline(0.0, color="#9aa2af",linewidth=1.0)
    ax.axvline(1.0, color="#9aa2af",linewidth=1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    
    info=fig.add_axes([0.72,0.13,0.25,0.71])
    info.set_xlim(0.0, 1.0)
    info.set_ylim(0.0, 1.0)
    info.axis("off")
    info.text(0.5, 0.98,"Harrison parameters",ha="center",va="top",
              fontsize=15,color=NAVY,fontweight="bold")
    parameter_lines = [
        rf"$\epsilon_s={EPS_S:.2f}\ \mathrm{{eV}}$",
        rf"$\epsilon_p={EPS_P:.2f}\ \mathrm{{eV}}$",
        rf"$d={D_NN:.2f}\ \mathrm{{\AA}},\quad a={A:.2f}\ \mathrm{{\AA}}$",
        rf"$V_{{ss\sigma}}={VSS:.3f}\ \mathrm{{eV}}$",
        rf"$V_{{sp\sigma}}={VSP:.3f}\ \mathrm{{eV}}$",
        rf"$V_{{pp\sigma}}={VPPS:.3f}\ \mathrm{{eV}}$",
        rf"$V_{{pp\pi}}={VPPP:.3f}\ \mathrm{{eV}}$",
    ]
    for j,line in enumerate(parameter_lines):
        info.text(0.5, 0.91-0.055*j,line, ha="center",va="top",fontsize=10.5)
    
    info.plot([0.05, 0.95], [0.49, 0.49], color=GRID,linewidth=1.3)
    info.text(0.5, 0.455, "Bandcontent", ha="center",va="top",
              fontsize=14,color=NAVY,fontweight="bold")
    legend_entries =list(zip(long_colors,long_labels))+[
        (GREEN,r"$E_-^{(\perp)}$ (twofold)"),
        (PURPLE,r"$E_+^{(\perp)}$ (twofold)"),
    ]
    for j,(color,label) in enumerate(legend_entries):
        y=0.398-0.048*j
        info.plot([0.10, 0.27], [y,y],color=color, linewidth=3.2)
        info.text(0.31, y,label,ha="left", va="center",fontsize=9.8)
    
    info.text(0.5, 0.075, "Path-Sampled Gap (shaded region):",
              ha="center",fontsize=10.5,color=PURPLE,fontweight="bold")
    info.text(0.5, 0.025, f"{gap:.3f} eV at $x_i$ = {cbm_x:.2f}",ha="center", fontsize=9.8,
              color=GRAY,fontweight="bold")
    
    fig.text(
        0.5,0.045,
        r"At $\Gamma$:one $s$ pair and two triply-degenerate $p$ levels; degeneracies split along$\Gamma$-X.",
        ha="center",fontsize=11.5,color=PURPLE,fontweight="bold",
    )
    fig.savefig(
        OUT/"si-diamond-sp3-gamma-x-bands-600dpi.png",
        dpi=300,
    )


if __name__=="__main__":
    main()
