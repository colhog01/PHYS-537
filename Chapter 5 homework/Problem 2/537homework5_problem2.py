from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

np.random.seed(42) # defining a random seed, so the 10 random point in the Gamma-level comparison are reproducible

# where to save the PNGs
OUT=Path(__file__).resolve().parents[2]/"Chapter5images"
OUT.mkdir(exist_ok=True)

# Harrison atomic term values and universal nearest-neighbor parameters.
A=5.65 #zincblende lattice constant, angstrom
D_NN=np.sqrt(3.0)*A/ 4.0
HBAR2_OVER_M=7.619964 #eVangstrom^2

# onsite energies and Harrison hopping potentials
EPS_S_GA,EPS_P_GA=-11.55,-5.67
EPS_S_AS,EPS_P_AS=-18.92,-8.98
VSS=-1.40* HBAR2_OVER_M/ D_NN**2
VSP=+1.84* HBAR2_OVER_M/ D_NN**2
VPPS=+3.24* HBAR2_OVER_M/ D_NN**2
VPPP=-0.81* HBAR2_OVER_M/ D_NN**2

# Harrison’s table gives lambda = V_SO/2. In an isolated p shell the
# j=3/2 to j=1/2 separation is 3 lambda, which will be shown.
LAMBDA_GA=0.058
LAMBDA_AS=0.140


DELTAS=(A/ 4.0) *np.array( # nearest neighbor vectors
    [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=float
)

# Conventional Cartesian coordinates in units of 2pi/a.
POINTS={ # high symmetry points
    "G":np.array([0.0,0.0,0.0]),
    "X":np.array([0.0,1.0,0.0]),
    "K":np.array([0.75,0.75,0.0]),
    "L":np.array([0.5,0.5,0.5]),
    "U":np.array([0.25,1.0,0.25]),
}
SEGMENTS=[("L","G"),("G","X"),("X","U"),("K","G")] # segments through which the path will be constructed

NAVY="#17488b"
BLUE="#2f6fb2"
CYAN="#1596a6"
ORANGE="#e4861b"
PURPLE="#542397"
RED="#cc3433"
GRAY="#6f7784"
GRID="#d9dee7"

# Dimensionless l=1 matrices in the real (px,py,pz) basis.
LX=np.array([[0,0,0],[0, 0,-1j],[0,1j,0]],complex)
LY=np.array([[0,0,1j],[0,0, 0],[-1j,0,0]],complex)
LZ=np.array([[0,-1j,0],[1j,0, 0], [0,0,0]],complex)
SIGMA=( # Pauli spin matrices
    np.array([[0, 1],[1,0]],complex),
    np.array([[0,-1j],[1j,0]],complex),
    np.array([[1, 0],[0,-1]],complex),
)

# more variables for the onsite and Harrison hopping energies, but for use in sympy objects
e_s_Ga, e_p_Ga = sp.symbols('epsilon_s^Ga epsilon_p^Ga',real=True)
e_s_As, e_p_As = sp.symbols('epsilon_s^As epsilon_p^As',real=True)
V_ss, V_sp, V_ps, V_pps, V_ppp = sp.symbols('V_ss V_sp V_ps V_pps V_ppp',real=True)
# sympy k-vector components and lattice parameter
k_x, k_y, k_z, a = sp.symbols('k_x k_y k_z a',real=True)

def hopping_block_sym(): # constructs hopping sum for sympy calculations
    """Ga-to-As 4x4 Slater-Koster block for q in units of 2pi/a."""
    # k=(2.0 *np.pi/A)*np.asarray(q,dtype=float)
    block=sp.zeros(4,4)
    for delta in DELTAS:
        delta = sp.Matrix(delta)
        direction=[float(d/D_NN) for d in delta] # unit bond vector
        direction=sp.Matrix(direction) # making sure the unit vector is a sympy object
        phase=sp.exp(sp.I*(delta[0]*k_x + delta[1]*k_y + delta[2]*k_z)) # phase factor
        
        # constructing the hopping block itself
        block[0,0]+=V_ss* phase
        for alpha,cosine in enumerate(direction):
            block[0,alpha+1]+= cosine *V_sp*phase
            block[alpha+1,0]-= cosine *V_sp*phase
        for alpha in range(3):
            for beta in range(3):
                value=(V_pps- V_ppp) *direction[alpha]* direction[beta]
                if alpha==beta:
                    value+=V_ppp
                block[alpha+1,beta+ 1]+=value*phase
    return block

# sympy onsite blocks
H_GA=sp.Matrix([[e_s_Ga,0,0,0], [0,e_p_Ga,0,0], [0,0,e_p_Ga,0], [0,0,0,e_p_Ga]])
H_AS=sp.Matrix([[e_s_As,0,0,0], [0,e_p_As,0,0], [0,0,e_p_As,0], [0,0,0,e_p_As]])


def hamiltonian8_sym(): # constructs hamiltonian for sympy calculations
    """Spinless GaAs Hamiltonian in site-resolved (s, px, py, pz) order."""
    t=sp.Matrix(hopping_block_sym()) # hopping component
    t_herm = t.conjugate().transpose() # for hermiticity
    
    # stacking onsite and hopping blocks to make a hermitian matrix
    top = sp.Matrix.hstack(sp.Matrix(H_GA),t)
    bot = sp.Matrix.hstack(t_herm,sp.Matrix(H_AS))
    h = sp.Matrix.vstack(top,bot)
    assert h == h.conjugate().transpose(), "sympy Hamiltonian not Hermitian"
    return h

def hopping_block(q): # constructs hopping sum for numpy calculations; uses the same calculation, structure as above
    """Ga-to-As 4x4 Slater-Koster block for q in units of 2pi/a."""
    k=(2.0 *np.pi/A)*np.asarray(q,dtype=float)
    block=np.zeros((4,4),dtype=complex)
    for delta in DELTAS:
        direction=delta/D_NN
        phase=np.exp(1j*np.dot(k,delta))
        block[0,0]+=VSS* phase
        for alpha,cosine in enumerate(direction):
            block[0,alpha+1]+= cosine *VSP*phase
            block[alpha+1,0]-= cosine *VSP*phase
        for alpha in range(3):
            for beta in range(3):
                value=(VPPS- VPPP) *direction[alpha]* direction[beta]
                if alpha==beta:
                    value+=VPPP
                block[alpha+1,beta+ 1]+=value*phase
    return block

# numpy onsite blocks
H_GA=np.diag([EPS_S_GA,EPS_P_GA, EPS_P_GA, EPS_P_GA])
H_AS=np.diag([EPS_S_AS,EPS_P_AS, EPS_P_AS, EPS_P_AS])


def hamiltonian8(q): # constructs hamiltonian for numpy calculations; uses the same calculation, structure as above
    """Spinless GaAs Hamiltonian in site-resolved (s, px, py, pz) order."""
    t=hopping_block(q)
    h = np.block([[H_GA, t],[t.conj().T,H_AS]])
    assert np.max(np.abs(h-h.conj().T))<1e-11, "numpy 8x8 failed Hermiticity check"
    return h

def embedded_site_l(site,angular):
    """Embed one p-shell angular-momentum matrix in the 8-orbital basis."""
    result=np.zeros((8,8),dtype=complex)
    start=0 if site=="Ga" else 4
    indices=[start+1, start +2,start+3]
    result[np.ix_(indices,indices)]=angular
    return result


def hamiltonian16(q):
    """Explicit-spin Hamiltonian in (all up; all down) ordering."""
    h16=np.kron(np.eye(2),hamiltonian8(q))
    for pauli,angular in zip(SIGMA,(LX,LY,LZ)):
        l8=(LAMBDA_GA*embedded_site_l("Ga", angular) + LAMBDA_AS *embedded_site_l("As",angular))
        h16+=np.kron(pauli,l8)
    assert np.max(np.abs(h16-h16.conj().T))<1e-11, "16x16 failed Hermiticity check"
    return h16




def build_path(points_per_segment=180): # builds the path to be sampled over
    coordinates,distances =[],[]
    ticks,labels,breaks=[0.0],["L"],[]
    position,previous_end =0.0,None
    for j,(start_name,end_name) in enumerate(SEGMENTS):
        start,end=POINTS[start_name],POINTS[end_name]
        connected=j== 0 or start_name==previous_end
        if not connected:
            breaks.append(len(coordinates))
            labels[-1]="U,K"
        ts=np.linspace(0.0,1.0,points_per_segment)
        
        if j > 0 and connected:
            ts=ts[1:]
        length=np.linalg.norm(end-start)
        for t in ts:
            coordinates.append((1.0- t)*start+t* end)
            distances.append(position+t *length)
        position+=length
        ticks.append(position)
        labels.append(r"$\Gamma$" if end_name== "G" else end_name)
        previous_end=end_name
    return np.asarray(coordinates),np.asarray(distances), ticks, labels, breaks
    
    
def insert_path_breaks(distance,values,breaks):
    result_x,result_y=distance.copy(), values.copy()
    for offset,index in enumerate(breaks):
        insert_at=index+offset
        result_x=np.insert(result_x, insert_at,np.nan)
        result_y=np.insert(result_y, insert_at,np.full(values.shape[1],np.nan), axis=0)
    return result_x,result_y

def plot_bands(): # plots the bands
    q_path,distance,ticks,labels,breaks=build_path() # define the path
    bands8=np.array([np.linalg.eigvalsh(hamiltonian8(q)) for q in q_path]) # sample the path, energies at every point, spinless
    bands16=np.array([np.linalg.eigvalsh(hamiltonian16(q)) for q in q_path]) # sample the path, energies at every point, spinful
    gamma8=np.linalg.eigvalsh(hamiltonian8(POINTS["G"])) # spinless gamma-point energies
    gamma16=np.linalg.eigvalsh(hamiltonian16(POINTS["G"])) # spinful gamma-point energies
    shifted8=bands8-gamma8[3] # shifts energies so vbm is arbitrary zero, spinless
    shifted16=bands16-gamma16[7] # shifts energies so vbm is arbitrary zero, spinful
    x8,y8= insert_path_breaks(distance, shifted8,breaks)
    x16,y16=insert_path_breaks(distance, shifted16,breaks)
    
    # calculate path-sampled gaps for each case
    gap8=gamma8[4]-gamma8[3]
    gap16=gamma16[8]-gamma16[7]
    split=gamma16[7]-gamma16[3]
    
    fig,axes=plt.subplots(1,2,figsize=(15.2,8.5),dpi=300,facecolor="white")
    fig.subplots_adjust(left=0.07,right=0.98, bottom=0.15, top=0.79,wspace=0.16)
    fig.suptitle("Zincblende GaAs in the nearest-neighbor Harrison model",
                 fontsize=21,color=NAVY,fontweight="bold",y=0.975)
    fig.text(0.5,0.905,
        r"Per site:$(s,p_x,p_y,p_z)$; eight spinless bands and sixteen explicit-spin bands",
        ha="center",fontsize=12.5,color=PURPLE,fontweight="bold")
    specifications =[
        (axes[0],x8,y8,4,8, rf"$8\times8$ spinless Hamiltonian"+"\n"+
        rf"Direct $\Gamma$ gap: {gap8:.3f} eV"),
        (axes[1],x16,y16,8,16,
        rf"$16\times16$ Hamiltonian with SOC"+"\n"+
        rf"$E_g(\Gamma) = {gap16:.3f}$ eV; $\Delta_{{SO}} = {split:.3f}$eV"),
    ]
    for ax,x,y, occupied, total, title in specifications:
        for band in range(occupied):
            ax.plot(x,y[:,band],color=BLUE,linewidth=1.65)
        for band in range(occupied,total):
            ax.plot(x,y[:,band],color=ORANGE,linewidth=1.65)
        for tick in ticks:
            ax.axvline(tick, color="#a8afba",linewidth=0.75,zorder=0)
        ax.axhline(0.0, color=GRAY,linewidth=1.0)
        ax.set_xlim(distance[0],distance[-1])
        ax.set_ylim(-13.5, 8.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels,fontsize=10.5)
        ax.set_title(title, fontsize=13.5,color=NAVY,fontweight="bold",pad=11)
        ax.grid(axis="y", color=GRID,linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$E-E_{\mathrm{VBM}}$ (eV)", fontsize=13)
    fig.text(0.5,0.060,
        "Blue: eight occupied spin states per primitive cell | Orange: empty states",
        ha="center",fontsize=11.5,color=GRAY, fontweight="bold")
    output=OUT/ "gaas-zincblende-sp3-bands-600dpi.png"
    fig.savefig(output,dpi=600)
    plt.close(fig)
    return output,gap8,gap16,split,gamma8,gamma16



def main():
    ######## part c ########
    bands_output,gap8,gap16,split,gamma8,gamma16=plot_bands()
    print(f"saved: {bands_output}")
    print(f"d = {D_NN:.9f} angstrom")
    print(f"Vss = {VSS:.9f}, Vsp = {VSP:.9f}, Vpp_sigma = {VPPS:.9f}, Vpp_pi = {VPPP:.9f} eV")
    print("Gamma spinless:", np.array2string(gamma8,precision=6))
    print("Gamma SOC:",np.array2string(gamma16,precision=6))
    print(f"Gamma valence SOC splitting = {split:.9f} eV")
    
    
    ######## part a ########
    H_atGamma = hamiltonian8_sym().subs({k_x:0,k_y:0,k_z:0}) # sympy hamiltonian at gamma
    display(H_atGamma)

    # to get the one s and 3 p blocks, restructure the hamiltonian so the s orbitals couple before the p orbitals
    # current spinless order = [0,1,2,3,4,5,6,7]
    
    # reordering to get orbital blocks
    reorder = []
    for i in range(8):
        if i == 0:
            reorder.append(i)
        else:
            for j in range(8):
                if (j-(i-1))%4 == 0 and j not in reorder:
                    reorder.append(j)

    permutation = sp.zeros(8,8)
    for new, old in enumerate(reorder):
        permutation[old,new] = 1

    H_atGamma_reorder = permutation.transpose()*H_atGamma*permutation
    H_atGamma_reorder = sp.simplify(H_atGamma_reorder) # reordered spinless sympy hamiltonian
    display(H_atGamma_reorder)
    
    # extract orbital blocks themselves, then verify their eigenvalues with the inital spinless hamiltonian
    sblock = H_atGamma_reorder[:2,:2]
    pblock = H_atGamma_reorder[2:4,2:4]
    H_new = sp.diag(sblock,pblock,pblock,pblock)
    assert H_new == H_atGamma_reorder
    print("The Hamiltonian has been reordered into a matrix with one two-site s-block and three two-site p-blocks along the diagonal.")
    assert H_new == H_new.conjugate().transpose()
    print("This representation is also Hermitian.")
    print("The basis is {s_Ga,s_As,px_Ga,px_As,py_Ga,py_As,pz_Ga,pz_As}")
    print()
    
    evals = H_new.eigenvals()
    for val,mult in evals.items():
        print(f'\nEigenvalue (multiplicity {mult}):')
        display(val)
        val = val.subs({e_s_Ga:EPS_S_GA, e_p_Ga:EPS_P_GA, e_s_As:EPS_S_AS, e_p_As:EPS_P_AS, 
                  V_ss:VSS, V_sp:VSP, V_pps:VPPS, V_ppp:VPPP
        }) # substitute in the onsite and hopping energies to calculate a number
        display(val)
    print()
    print()
    print()
    re_eigenvals = H_atGamma_reorder.eigenvals()
    for val,mult in re_eigenvals.items():
        print(f'\nEigenvalue (multiplicity {mult}):')
        display(val)
        val = val.subs({e_s_Ga:EPS_S_GA, e_p_Ga:EPS_P_GA, e_s_As:EPS_S_AS, e_p_As:EPS_P_AS, 
                  V_ss:VSS, V_sp:VSP, V_pps:VPPS, V_ppp:VPPP
        })
        display(val)
    
    
    ######### part b ###########
    p_index_by_site = [1,2,3,9,10,11,5,6,7,13,14,15] # in groups of 3: Ga spin up, Ga spin down, As spin up, As spin down
    H16_p_atGamma = hamiltonian16([0,0,0])[np.ix_(p_index_by_site,p_index_by_site)] # reordering spinful hamiltonian by site, spin direction

    # building a unitary transformation to total angular momentum basis using Clebsche-Gordan coefficients
    # (px,py,pz)x(up,down) --> |j,m_j>.
    # j=3/2,m_j=3/2:  -1/sqrt(2)*(|px>+i|py>)|up>
    # j=3/2,m_j=-3/2:  1/sqrt(2)*(|px>-i|py>)|down>
    # j=3/2,m_j=1/2:  -1/sqrt(6)*(|px>+i|py>)|down> + sqrt(2/3)*|pz>|up>
    # j=3/2,m_j=-1/2:  1/sqrt(6)*(|px>-i|py>)|up> + sqrt(2/3)*|pz>|down>
    # j=1/2,m_j=1/2:   1/sqrt(3)*(|px>+i|py>)|down> + 1/sqrt(3)*|pz>|up>
    # j=1/2,m_j=-1/2: -1/sqrt(3)*(|px>-i|py>)|up> + 1/sqrt(3)*|pz>|down>
    u = np.zeros((6,6),dtype=complex)
    u[:,0] = [-1/np.sqrt(2),-1j/np.sqrt(2),0,0,0,0]
    u[:,1] = [0,0,np.sqrt(2/3),-1/np.sqrt(6),-1j/np.sqrt(6),0]
    u[:,2] = [1/np.sqrt(6),-1j/np.sqrt(6),0,0,0,np.sqrt(2/3)]
    u[:,3] = [0,0,0,1/np.sqrt(2),-1j/np.sqrt(2),0]
    u[:,4] = [0,0,1/np.sqrt(3),1/np.sqrt(3),1j/np.sqrt(3),0]
    u[:,5] = [-1/np.sqrt(3),1j/np.sqrt(3),0,0,0,1/np.sqrt(3)]

    U = np.block([[u, np.zeros((6,6))], [np.zeros((6,6)), u]]) # unitary matrix that transforms to angular momentum basis

    H16_spin_blocks = U.conj().T@H16_p_atGamma@U
    print("Transforming to the angular momentum basis, to the new basis is:\n"
          "{|3/2,3/2>_Ga,|3/2,1/2>_Ga,|3/2,-1/2>_Ga,|3/2,-3/2>_Ga,|1/2,1/2>_Ga,|1/2,-1/2>_Ga,"
          "|3/2,3/2>_As,|3/2,1/2>_As,|3/2,-1/2>_As,|3/2,-3/2>_As,|1/2,1/2>_As,|1/2,-1/2>_As} \n"
          )
    
    for i in range(12):
        diff = np.linalg.eigvalsh(H16_spin_blocks)[i]-np.linalg.eigvalsh(H16_p_atGamma)[i]
        assert np.isclose(diff,0), "Eigenvalues cannot be verified"
    print("Eigenvalues verified numerically. \n")
    
    #### reducing to two-site j-blocks####
    j32_blocks = [] # to hold the Hamiltonian (at gamma) block for total angular momentum = 3/2
    for i in range(4):
        block = H16_spin_blocks[np.ix_([i,6+i],[i,6+i])] # ix brackets represent Ga state, As state respectively
        j32_blocks.append(block)
    
    j12_blocks = [] # to hold the Hamiltonian (at gamma) block for total angular momentum = 1/2
    for i in range(2):
        block = H16_spin_blocks[np.ix_([4+i,10+i],[4+i,10+i])] # ix brackets represent Ga state, As state respectively
        j12_blocks.append(block)
    
    a,b=0,0 # for logging the multiplicity of a block, finding the quartet/doublet
    for i in j32_blocks[1:]:
        assert np.allclose(j32_blocks[0],i)
        a+=1
    for i in j12_blocks[1:]:
        assert np.allclose(j12_blocks[0],i)
        b+=1
    ang_mom_energies = []
    for split in np.linalg.eigvalsh(j32_blocks):
        for val in split:
            ang_mom_energies.append(val)
    for split in np.linalg.eigvalsh(j12_blocks):
        for val in split:
            ang_mom_energies.append(val)

    ang_mom_energies = np.sort(np.array(ang_mom_energies)) # collecting all the energies from the blocks for verification
    for i in range(12): # verification
        diff = ang_mom_energies[i]-np.linalg.eigvalsh(H16_p_atGamma)[i]
        assert np.isclose(diff,0), "Eigenvalues cannot be verified"
    print("Angular momentum blocks' eigenvalues verified numerically. \n")
    
    spinset_labels = {1:"Doublet",3:"Quartet"}
    label32, label12 = spinset_labels.get(a,"Other"),spinset_labels.get(b,"Other")
    
    print(f"The p-shells are identical with a {label32} and a {label12}.\n")
    
    # angular momentum blocks for Gallium and Arsenic
    j32 = j32_blocks[0]
    j12 = j12_blocks[0]
    
    
    Ga_j32 = j32[0,0]
    As_j32 = j32[1,1]
    
    Ga_j12 = j12[0,0]
    As_j12 = j12[1,1]
    
    # to determine the total separation scalar, should be 3*lambda
    total_lambda = 0 
    for i in range(-2,3):
        if np.isclose((Ga_j32-EPS_P_GA)/LAMBDA_GA,i) and np.isclose((As_j32-EPS_P_AS)/LAMBDA_AS,i):
            print(f"{label32} Splitting: {i}*lambda")
            total_lambda += abs(i)
    for i in range(-2,3):
        if np.isclose((Ga_j12-EPS_P_GA)/LAMBDA_GA,i) and np.isclose((As_j12-EPS_P_AS)/LAMBDA_AS,i):
            print(f"{label12} Splitting: {i}*lambda")
            total_lambda += abs(i)
    print(f"The total j=3/2 to j=1/2 separation is {total_lambda}*lambda \n")
    
    # calculating the mean Gallium weight in four-state valence-edge
    ga_indices=[0,1,2 3,8,9,10,11] # Ga indices in SOC site,orbital basis
    vectors=np.linalg.eigh(hamiltonian16([0,0,0]))[1] # weights come from the eigenvectors components
    weights_ga=np.sum(np.abs(vectors[ga_indices,:])**2, axis=0)
    n_ga=np.mean(weights_ga[4:8])
    print(f"The mean Ga weight in the four-state valence-edge manifold is {n_ga:.6}.")
    
    ######## part d ########
    herm_errs, sym_errs = [], [] # to log the hermiticity and symmetry errors
    spectra = {"Spinless":[],"SOC":[]} # to collect the energies for the spinless and spinful cases
    random_q = np.random.uniform(-1.00,1.00,size=(10,3)) # 10 reproducible, random vectors centered around gamma
    energies_8p, energies_8m, energies_16p, energies_16m = [],[],[],[] # lists to hold the eigenvalues for the spinless and spinful cases at +k (p) and -k (m)
    for q in random_q: # calculate the errors and energies
        for label, h in (("Spinless", hamiltonian8),("SOC",hamiltonian16)):
            Hp = h(q)
            Hm = h(-q)
            
            herm_errs.append(max(np.max(np.abs(Hp-Hp.conj().T)),np.max(np.abs(Hm-Hm.conj().T))))
            energy_p = np.linalg.eigvalsh(Hp)
            energy_m = np.linalg.eigvalsh(Hm)
            sym_errs.append(np.max(np.abs(energy_p-energy_m)))
            spectra[label].append((energy_p,energy_m))

    herm_err_max = max(herm_errs)
    sym_err_max = max(sym_errs)
    assert herm_err_max<1e-11 and sym_err_max<1e-11 # desire that the errors be sufficiently small ~~ 0
    print("max herm err = ", herm_err_max)
    print("max sym err = ", sym_err_max)
    
    # plotting the level comparison
    fig, axes = plt.subplots(1,2,figsize=(14,8), sharey=True,facecolor='white')
    x = np.arange(len(random_q))
    for ax,label,occupied,title in ((axes[0],"Spinless",4,r"Spinless $8\times8$"), (axes[1],"SOC",8,r"with SOC $16\times16$")):
        for i, (ep,em) in enumerate(spectra[label]):
            for band,(e1,e2) in enumerate(zip(ep,em)):
                color1=BLUE if band<occupied else ORANGE
                ax.plot(
                    [x[i]-0.1,x[i]+0.1],[e1,e2],color=color1,alpha=0.7,
                    linewidth=1,marker='o',markersize=3
                )
        ax.set_title(title,color=NAVY,fontweight='bold')
        ax.set_xlabel("Rand-Pt. Index")
        ax.set_xticks(x,labels=np.arange(1,len(random_q)+1))
        ax.grid(True,color=GRID,linestyle='--',alpha=0.7)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel("Energy (eV)")
    plt.suptitle("10 Random-Point $\\Gamma$-Level Comparison (k vs -k)",fontsize=14,color=NAVY,fontweight='bold',y=0.98)
    plt.tight_layout()
    output=OUT/ "gaas-zincblende-sp3-Glevel-comparison-600dpi.png"
    fig.savefig(output,dpi=600)
    plt.close(fig)
    

if __name__=="__main__":
    main()












