# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 10:34:22 2026

@author: 12242
"""

import numpy as np
import scipy as sp
from matplotlib import pyplot as plt
from pathlib import Path

OUT=Path(__file__).resolve().parents[0]/"PHYS537_Final"
OUT.mkdir(exist_ok=True)

B = 7.619964 # eV*angstrom^2
hbar = 6.582119569e-16 # eV*s, reduced Planck's constant
c = 299792458 # m/s, speed of light
eps0 = 8.8541878128e-12 # F/m, permittivity of free space

#### Part a ####

a = B/2 #eV*angstrom^2
delta = 2.00 #eV
P = 8.00 #eV*angstrom^2, band-mixing parameter


def exact_energies(q): # exact energies as calculated in the summry
    Ep = a*q**2 + np.sqrt((delta/2)**2+(P*q)**2)
    Em = a*q**2 - np.sqrt((delta/2)**2+(P*q)**2)
    return Ep, Em

me_cond = B/(2*(a+(P**2)/2)) # conduction electron mass, units of m_e
me_val = B/(2*(a-(P**2)/2)) # valence electron mass, units of m_e
m_hole = me_val # hole mass, units of m_e

for dq in [0.002,0.001,0.0005]: # calculating symmetric differences to verify masses
    
    # differentiating twice symmetrically the exact energies to calculate masses
    Ep_dq_upper,Em_dq_upper = exact_energies(dq)
    Ep_0,Em_0 = exact_energies(0.0)
    Ep_dq_lower,Em_dq_lower = exact_energies(-dq)
    d2Ep_dq2 = (Ep_dq_upper-2*Ep_0+Ep_dq_lower)/(dq**2)
    d2Em_dq2 = (Em_dq_upper-2*Em_0+Em_dq_lower)/(dq**2)
    # checking masses
    me_cond_num = B/d2Ep_dq2
    me_val_num = B/d2Em_dq2
    assert np.isclose(abs(me_cond_num-me_cond),0.0,atol=1e-5)
    assert np.isclose(abs(me_val_num-me_val),0.0,atol=1e-5)
    print(f"Verifying masses at {dq} angstrom^-1:")
    print(f"me_cond: {me_cond_num:.6f} me (Diff: {abs(me_cond_num-me_cond):.6f})")
    print(f"me_val: {me_val_num:.6f} me (Diff: {abs(me_val_num-me_val):.6f})")

# visually comparing the exact and quadratic dispersions
q_space = np.linspace(-0.12,0.12,600)
Ep_exact,Em_exact = exact_energies(q_space)
Ep_quad = (delta/2) + (a + (P**2 /delta))*q_space**2
Em_quad = -(delta/2) + (a - (P**2 /delta))*q_space**2

plt.figure(figsize=(8,6))
plt.plot(q_space,Ep_exact,'r-',label='Exact $E_+$')
plt.plot(q_space,Ep_quad,'r--',label='Quadratic $E_+$')
plt.plot(q_space,Em_exact,'b-',label='Exact $E_-$')
plt.plot(q_space,Em_quad,'b--',label='Quadratic $E_-$')
plt.xlabel('Wavevector $q$ (amgstrom^-1)')
plt.ylabel('Energy (ev)')
plt.title('Two-Band Exact and Quadratic Dispersions')
plt.legend()
plt.grid(True,linestyle=':',alpha=0.6)
plt.tight_layout()
output=OUT/ "local-band-mixing-exact_vs_quadratic-600dpi.png"
plt.savefig(output,dpi=600)
plt.show()

#### Part b ####
E_photon = 2.00 # eV, hbar*omega, photon energy
eps = 4 + 3j # relative dielectric function at the given photon energy
N = np.sqrt(eps) # passive refractive index
n = N.real # refractive index
k = N.imag # extinction coefficient
R = ((1-n)**2 + k**2)/((1+n)**2 + k**2) # normal-incidence intensity reflectivity from vacuum
alpha = (2*E_photon*k)/(hbar*c) # m^-1, absorption coefficient
penetration = 1/alpha*1e9

print("\n\nOptical Constants")
print(f"Refractive Index (n): {n:.6f}")
print(f"Extinction Coefficient (kappa): {k:.6f}")
print(f"Intensity Reflectivity (R): {R:.6f} ({R*100:.3f}%)")
print(f"Intensity Absorption Coefficient (alpha): {alpha:.6e} m^-1")
print(f"Intensity Penetration Depth: {penetration:.6f} nm\n\n")


#### Part c ####
X = 100e-12 # m/V, second-order susceptibility
E0 = 1e7 # V/m, internal field amplitude
w = 2*np.pi*1e14 # arbitrary angular frequency for calculations
P2w = eps0*X*E0**2 # polarization 2w term
peak_100=0 # real peak 2w amplitude along (100)
peak_110=P2w/2 # real peak 2w amplitude along (110)
peak_111=P2w/np.sqrt(3) # # real peak 2w amplitude along (111)

print("Peak real 2-omega amplitudes (C/m^2)")
print(f"Along [100]: {peak_100:.6e}")
print(f"Along [110]: {peak_110:.6e}")
print(f"Along [111]: {peak_111:.6e}\n")

t_space=np.linspace(0,3e-14,1000) # set of values for time-dependent fitting
Et = E0*np.cos(w*t_space) # internal field

e_vec=np.array([1,1,1])/np.sqrt(3) # unit vector along (111) for verification
# field coordinates
Ex=e_vec[0]*Et
Ey=e_vec[1]*Et
Ez=e_vec[2]*Et

Pzt=2*eps0*X*Ex*Ey # DC polarization term

def polarization(t,p_dc,p_2w):
    return p_dc+p_2w*np.cos(2*w*t)

popt,_=sp.optimize.curve_fit(polarization,t_space,Pzt) # fits the parameters in the polarization function based on the t-values through least squares optimization 
P_DC_fit,P_2w_fit=popt # fitted DC and 2w terms

vector_2w_fit=np.sqrt(3)*P_2w_fit # fitted total 2w vector magnetude
assert np.isclose(abs(vector_2w_fit-peak_111),0) # verify that the fitted and calculated 2w values are the same, up to default tolerance
print("Time-Trace Fitting for [111]")
print(f"Cartesian component P_z,2w: {P_2w_fit:.6e}")
print(f"Expected cartesian component: {P2w/3:.6e}")
print(f"Total 2w vector mag: {vector_2w_fit:.6e}")
print(f"Analytical tota1 2w vec mag: {peak_111:.6e}")
print(f"Fitting diff: {abs(vector_2w_fit-peak_111):.2e}")

































































