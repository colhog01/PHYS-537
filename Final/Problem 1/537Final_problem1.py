# -*- coding: utf-8 -*-
"""
Created on Fri Nov  6 16:52:03 2026

@author: 12242
"""

""" Final, Problem 1 """
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[0]/"PHYS537_Final"
OUT.mkdir(exist_ok=True)

dcc = 1.54 # angstrom, C-C bond length
dch = 1.09 # angstrom, C-H bond length

es = -19.38 # eV, Carbon s-orbital on-site energy
ep = -11.07 # eV, Carbon p-orbital on-site energy
eh = -13.60 # eV, Hydrogen s-orbital on-site energy

valence_C = 4 # number of valence electrons per neutral Carbon
valence_H = 1 # number of valence electrons per neutral Hydrogen
C_count = 6 # number of Carbon sites per cyclohexane molecule
H_count = 2*C_count # number of Hydrogen sites per cyclohexane molecule
total_valence = valence_C*C_count + valence_H*H_count
num_occupied = int(total_valence/2)
print(f"Total valence electrons in the molecule: {total_valence}. Number of occupied orbitals: {num_occupied}.")


def C(i,R): # calculates the coordinates of the C sites
    i = i%6
    angle = i*np.pi/3
    Ci = np.array([2*np.sqrt(2)*dcc*np.cos(angle)/3, 2*np.sqrt(2)*dcc*np.sin(angle)/3, dcc*((-1)**i)/6])
    Ci = Ci@R
    return Ci

def b(i,R): # unit vector for the C-C bonds
    return (C(i-1,R) - C(i,R))/dcc, (C(i+1,R) - C(i,R))/dcc

def n(i,R):
    num = np.cross(b(i,R)[0], b(i,R)[1])
    denom = np.linalg.norm(num)
    return num/denom

def h(i,R): # unit vector for the C-H bonds
    return -0.5*(b(i,R)[0] + b(i,R)[1]) - np.sqrt(2/3)*n(i,R), -0.5*(b(i,R)[0] + b(i,R)[1]) + np.sqrt(2/3)*n(i,R)

def H(i,R): # calculates the coordinates of the H sites
    return C(i,R) + dch*h(i,R)[0], C(i,R) + dch*h(i,R)[1]


""" Harrison parameters, V_ll'm = n_ll'm * (hbar/d)^2 / m_e """

n_sso, n_spo, n_ppo, n_ppp = -1.32, 1.42, 2.22, -0.63
B = 7.6199964 # eV*angstrom^2, hbar-squared divided by electron mass

# for C-C hopping:
Vsso_CC, Vspo_CC, Vppo_CC, Vppn_CC = n_sso*B/(dcc**2), n_spo*B/(dcc**2), n_ppo*B/(dcc**2), n_ppp*B/(dcc**2)

# for C-H hopping (no ppo or ppp since gs-H doesn't have p-electrons):
Vsso_CH, Vspo_CH = n_sso*B/(dch**2), n_spo*B/(dch**2)


""" constructing the Hamiltonian: 6 Carbons each with 4 orbitals (2s,2px,2py,2pz)""" 
""" and 12 Hydrongens each with 1 1s orbital = 24 + 12 = 36-orbital basis """

def direction_cosines(r1, r2): # function to calculate the direction cosines for a given bond
    r = r2 - r1
    rhat = r/np.linalg.norm(r)
    l, m, n = rhat[0], rhat[1], rhat[2]
    return l, m, n

def CC_intersite(i,C_coords): # function to calculate the C-C bond intersite blocks
    j = (i+1)%6
    u = C_coords[j] - C_coords[i]
    u = u/np.linalg.norm(u)
    ccblock = np.zeros((4, 4))
    ccblock[0,0] = Vsso_CC
    ccblock[0,1:] = -Vspo_CC * u
    ccblock[1:,0] = Vspo_CC * u
    ccblock[1:,1:] = (
        Vppn_CC*np.eye(3)
        + (Vppo_CC - Vppn_CC)*np.outer(u,u)
    )

    return ccblock

def CH_intersite(i,sign,C_coords,H_coords): # function to calculate the C-H bond intersite blocks
    u = H_coords[(i, sign)] - C_coords[i]
    u = u/np.linalg.norm(u)
    chblock = np.zeros((4, 1))
    chblock[0,0] = Vsso_CH
    chblock[1:,0] = Vspo_CH*u

    return chblock



def Hamiltonian(C_coords,H_coords): # 36-by-36 cylcohexane Hamiltonian
    H_full = np.zeros((36,36))
    
    for i in range(6): # placing onsite energies
        j = (i+1)%6
        
        # on-site blocks
        ## carbon
        n_C = 4*i
        H_full[n_C, n_C] = es
        H_full[n_C+1, n_C+1] = ep
        H_full[n_C+2, n_C+2] = ep
        H_full[n_C+3, n_C+3] = ep
        ## hydrogen
        n_H = 24 + 2*i
        H_full[n_H, n_H] = eh
        H_full[n_H+1, n_H+1] = eh
    
        # placing the hopping terms
        CC_block = CC_intersite(i,C_coords) # C-C intersite block
        
        c_ix = np.arange(4*i, 4*(i+1)) # an array to provide a first Carbon atom index
        c_jx = np.arange(4*j, 4*(j+1)) # an array to provide a second Carbon atom index
        H_full[np.ix_(c_ix,c_jx)] = CC_block # inserting the C-C intersite block
        H_full[np.ix_(c_jx,c_ix)] = CC_block.T
        
        for j, sign in enumerate(["-", "+"]):
            CH_block = CH_intersite(i,sign,C_coords,H_coords) # C-H intersite block
            H_index = n_H + j # index for a Hydrogen atom attached to the i-th Carbon atom
            H_full[c_ix,H_index] = CH_block[:,0] # inserting the C-H intersite block
            H_full[H_index,c_ix] = CH_block[:,0]
    assert np.allclose(H_full, np.transpose(H_full)), "Hamiltonian isn't hermitian" # verify the Hamiltonian is hermitian
    return H_full

def rotation_matrix(alpha,beta,gamma): # constructs a matrix using a choice of Euler angles to rotate the cyclohexane
    Rx = np.array([ # rotation about the x-axis
        [1,0,0],
        [0,np.cos(alpha),-np.sin(alpha)],
        [0,np.sin(alpha),np.cos(alpha)]
    ])
    Ry = np.array([ # rotation about the y-axis
        [np.cos(beta),0,np.sin(beta)],
        [0,1,0],
        [-np.sin(beta),0,np.cos(beta)]
    ])
    Rz = np.array([# rotation about the z-axis
        [np.cos(gamma),-np.sin(gamma),0],
        [np.sin(gamma),np.cos(gamma),0],
        [0,0,1]
    ])
    return Rx@Ry@Rz 

R0 = rotation_matrix(0,0,0) # no rotation, initial orientation of cyclohexane as described by the problem
R1 = rotation_matrix(2.02, 0.47, 1.39) # rotation, choice of angles had no thought put into it

C_coords_original = [] # to hold the unrotated coordinates of the carbon atoms
for i in range(6): # calculate all the C coordinates
    C_coords_original.append(C(i,R0))
C_coords_original = np.array(C_coords_original)
H_coords_original = {} # same thing as above but for hydrogen. brackets to label the two H's for each C
for i in range(6): # calculate the H coordinates
    H_coords_original[(i, '-')] = H(i,R0)[0]
    H_coords_original[(i, '+')] = H(i,R0)[1]

C_coords_rotated = [] # to hold the rotated C coords
for i in range(6): # calculate the rotated C coords
    C_coords_rotated.append(C(i,R1))
C_coords_rotated = np.array(C_coords_rotated)
H_coords_rotated = {} # to hold the rotated H coords
for i in range(6): # calculate the rotated H coords
    H_coords_rotated[(i, '-')] = H(i,R1)[0]
    H_coords_rotated[(i, '+')] = H(i,R1)[1]

Ham_original = Hamiltonian(C_coords_original,H_coords_original) # hamiltonian of unrotated molecule
Ham_rotated = Hamiltonian(C_coords_rotated, H_coords_rotated) # hamiltonian of rotated molecule
display(Ham_original)
vals = np.linalg.eigvalsh(Ham_original) # unrotated eigenvalues
vals = vals[np.argsort(vals)]
assert np.isclose(np.sum(vals),np.sum(np.diag(Ham_original)))
print(f"Eigenvalue sum: {np.sum(vals)}. Trace: {np.sum(np.diag(Ham_original))}")


## verify bond length, no rotation
length_CC = [] # holds all the calculated C-C bond lengths
length_CH = [] # holds all the calculated C-H bond lengths
for i in range(6):
    j = (i+1)%6
    length_CC.append(np.linalg.norm(C_coords_original[j]-C_coords_original[i]))
    for sign in ['-','+']:
        length_CH.append(np.linalg.norm(H_coords_original[(i,sign)]-C_coords_original[i]))

for val in length_CC: # confirm each C-C bond length is un changed
    assert np.isclose(val,dcc), "CC bond length mismatch"
print(f"Verifying CC bond length: given = {dcc} angstrom, calculated = {length_CC[0]:.6} angstrom.")
for val in length_CH: # confirm each C-H bond length is un changed
    assert np.isclose(val,dch), "CH bond length mismatch"
print(f"Verifying CH bond length: given = {dch} angstrom, calculated = {length_CH[0]:.6} angstrom.\n")

## verify the direction cosines are all +/- 1/3
for i in range(6): # calculate the unit bond vectors at the i-th carbon site
    CC_bond1 = (C_coords_original[(i-1)%6]-C_coords_original[i])/dcc
    CC_bond2 = (C_coords_original[(i+1)%6]-C_coords_original[i])/dcc
    CH_bond1 = (H_coords_original[(i,'-')]-C_coords_original[i])/dch
    CH_bond2 = (H_coords_original[(i,'+')]-C_coords_original[i])/dch
    
    bond_vectors = [CC_bond1, CC_bond2, CH_bond1, CH_bond2]
    dir_cos = []
    for u in range(4): # confirm 1/3-ness for each of a bond vector's direction cosines
        for v in range(u+1,4):
            cosine = np.dot(bond_vectors[u],bond_vectors[v])
            assert np.isclose(np.abs(cosine),1/3)
            dir_cos.append(cosine)
    print(f"Carbon {i} direction cosines: {np.array([round(j,6) for j in dir_cos])}")

## tabulating the eigenvalues and occupations for unrotated C6H12
occupied_orbitals = []
for i in range(len(vals)): # ordering the occupations, the lower half of the 
                           # eigenstates should be occupied by two electrons 
                           # and the upper half should be empty since C6H12 
                           # has even number of valence electrons
    if i < num_occupied:
        occupied_orbitals.append(2)
    else:
        occupied_orbitals.append(0)

orbital_data = { # data to be presented in a table
    'Orbital': range(1,37),
    'Energy': vals,
    'Occupation': occupied_orbitals
}
levels = pd.DataFrame(orbital_data) # data table
display(levels)

homo = vals[num_occupied-1] # highest occupied orbital
lumo = vals[num_occupied] # lowest unoccupied orbital
separation = lumo-homo # homo-lumo gap


############# performing all the same calculations for the rotated cyclohexane,
#             each calculation is exactly the same in the way it appears in the 
#             code. the only difference is the angle used to calculate each atom's
#             coordinates, which effects the rest of the functions too. the 
#             expected result is that every assertion is verified and the energy
#             levels will be the same too. 
Ham_rot = Hamiltonian(C_coords_rotated,H_coords_rotated)
display(Ham_rot)
vals_rot, vecs_rot = np.linalg.eigh(Ham_rot)
vals_rot = vals_rot[np.argsort(vals_rot)]
vecs_rot = vecs_rot[:, np.argsort(vals_rot)]
assert np.allclose(vals,vals_rot)
assert np.isclose(np.sum(vals_rot),np.sum(np.diag(Ham_rot)))
print(f"ROTATED: Eigenvalue sum: {np.sum(vals_rot)}. Trace: {np.sum(np.diag(Ham_rot))}")

length_CC_rot = []
length_CH_rot = []
for i in range(6):
    j = (i+1)%6
    length_CC_rot.append(np.linalg.norm(C_coords_rotated[j]-C_coords_rotated[i]))
    for sign in ['-','+']:
        length_CH_rot.append(np.linalg.norm(H_coords_rotated[(i,sign)]-C_coords_rotated[i]))

for val in length_CC_rot:
    assert np.isclose(val,dcc), "ROTATED: CC bond length mismatch"
print(f"ROTATED: Verifying CC bond length: given = {dcc} angstrom, calculated = {length_CC[0]:.6} angstrom.")
for val in length_CH_rot:
    print(val,dch)
    assert np.isclose(val,dch), "ROTATED: CH bond length mismatch"
    
print(f"ROTATED: Verifying CH bond length: given = {dch} angstrom, calculated = {length_CH_rot[0]:.6} angstrom.\n")

for i in range(6):
    CC_bond1_rot = (C_coords_rotated[(i-1)%6]-C_coords_rotated[i])/dcc
    CC_bond2_rot = (C_coords_rotated[(i+1)%6]-C_coords_rotated[i])/dcc
    CH_bond1_rot = (H_coords_rotated[(i,'-')]-C_coords_rotated[i])/dch
    CH_bond2_rot = (H_coords_rotated[(i,'+')]-C_coords_rotated[i])/dch
    
    bond_vectors_rot = [CC_bond1_rot, CC_bond2_rot, CH_bond1_rot, CH_bond2_rot]
    dir_cos_rot = []
    for u in range(4):
        for v in range(u+1,4):
            cosine_rot = np.dot(bond_vectors_rot[u],bond_vectors_rot[v])
            assert np.isclose(np.abs(cosine_rot),1/3)
            dir_cos.append(cosine_rot)
    print(f"ROTATED: Carbon {i} direction cosines: {np.array([round(j,6) for j in dir_cos])}")

occupied_orbitals_rot = []
for i in range(len(vals)):
    if i < num_occupied:
        occupied_orbitals_rot.append(2)
    else:
        occupied_orbitals_rot.append(0)

orbital_data_rot = {
    'Orbital': range(1,37),
    'Energy': vals_rot,
    'Occupation': occupied_orbitals_rot
}
levels_rot = pd.DataFrame(orbital_data_rot)
display(levels_rot)

homo_rot = vals[num_occupied-1]
lumo_rot = vals[num_occupied]
separation_rot = lumo_rot-homo_rot



# plotting the energy level diagrams for both unrotated and rotated C6H12, side-by-side
fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,10), sharey=True)
for i, val in enumerate(vals):
    color = 'blue' if occupied_orbitals[i]==2 else 'orange'
    ax1.hlines(val,0.2,0.8,colors=color,linestyles='solid',linewidth=2)
    ax1.text(0.85,val,f"{val:.2f} eV, {occupied_orbitals[i]}e",va='center',fontsize=9)
ax1.axhspan(homo,lumo,color='gray',alpha=0.2,label='HOMO-LUMO Gap')
ax1.set_xlim(0,1.3)
ax1.set_title('Unrotated Cyclohexane Energy Levels')
ax1.set_ylabel('Energy (eV)')
ax1.set_xticks([])
ax1.grid(axis='y',linestyle='--',alpha=0.5)

for i, val in enumerate(vals_rot):
    color = 'blue' if occupied_orbitals[i]==2 else 'orange'
    ax2.hlines(val,0.2,0.8,colors=color,linestyles='solid',linewidth=2)
    ax2.text(0.85,val,f"{val:.2f} eV, {occupied_orbitals[i]}e",va='center',fontsize=9)
ax2.axhspan(homo_rot,lumo_rot,color='gray',alpha=0.2,label='HOMO-LUMO Gap')
ax2.set_xlim(0,1.3)
ax2.set_title('Rotated Cyclohexane Energy Levels')
ax2.set_ylabel('Energy (eV)')
ax2.set_xticks([])
ax2.grid(axis='y',linestyle='--',alpha=0.5)

infobox = dict(boxstyle='round,pad=0.2',facecolor='white',alpha=0.7)
fig.text(0.5,0.5,f"HOMO-LUMO Gap: {separation:.6f} eV",transform=fig.transFigure,
            fontsize=12,verticalalignment='bottom',horizontalalignment='right',
            bbox=infobox)

plt.suptitle('Energy Level Comparison')
plt.tight_layout()
output=OUT/ "cyclohexane-energy-levels-600dpi.png"
fig.savefig(output,dpi=600)
plt.show()

















