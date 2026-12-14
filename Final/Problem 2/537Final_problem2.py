# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 18:49:53 2026

@author: 12242
"""

from matplotlib import pyplot as plt
import numpy as np

 
hbar = 6.582119569e-16 # eV*s, reduced Planck's constant
B = 7.6199964 # eV*angstrom^2, hbar-squared divided by electron mass
q_e = 1.602176634e-19 # C, elementary charge
ns = 1e14 # cm^-2, areal number density
spin_deg = 2 # spin degeneracy

cm_to_ang = 10**8 # convert cm to angstrom
ns_ang2 = ns/(cm_to_ang**2) # number density in angstrom^-2

kF_gas = np.sqrt(2*np.pi*ns_ang2) #angstrom^-2, Fermi wavevector

def E_gas(k): # calculates the energy based on the wavevector
    if type(k) == np.array:
        return (B/2)*np.dot(k)
    else:
        k = float(k)
        return (B/2)*k**2

EF_gas = E_gas(kF_gas) # eV, Fermi energy

DOS = (cm_to_ang**2)/(np.pi*B) # density of states per unit area
total_n = DOS*EF_gas
KE_mean = 0.5*EF_gas # mean kinetic energy
assert np.isclose(total_n,ns), f"{total_n/ns}"
print(f"Fermi energy and associated wavevector: E_F = {EF_gas:.4f} eV, k_F = {kF_gas:.4f} angstrom^-2")
print(f"DOS = {DOS:.6} eV^-1*angstrom^-2, total particle number = {total_n} angstrom^-2, average kinetic energy = {KE_mean:.6} eV")


e0 = 0 # eV, reference energy
cps = [0,2] # electron counts per site
a = 3.00 # angstrom, lattice constant
t = -1.00 # eV, hopping parameter
delta_k = 0.0200 # angstrom^-1, occupied wavevector shift due to impulse
v = 1 # counts-per-site of interest
N = [1000,2000,4000] # various sizes for integrating
def E_chain(k): # calculate the energy dependent on 1D wavevector
    return e0 + 2*t*np.cos(k*a)
def group_vel(k): # group velocity, based on calcultion in summary
    return -2*t*a/hbar*np.sin(k*a)

def current(start,stop,num_pts): # calculate the charge current with midpoint integration, based on formula from assignment prompt
    dk = (stop-start)/num_pts
    midpoints = np.linspace(start+dk/2, stop-dk/2,num_pts)
    current = -(q_e/np.pi)*np.sum(group_vel(midpoints+delta_k))*dk
    return current

kF_chain = np.pi*v/(2*a) # fermi wavevector, half-filling
analytical_current = 4*q_e*t*np.sin(kF_chain*a)*np.sin(delta_k*a)/(np.pi*hbar) # expected current, based on calculation in the summary
for n in N: # verify for each size
    numerical_current = current(-kF_chain,kF_chain,n)
    assert np.isclose(analytical_current,numerical_current)
    print(f"numerical: {numerical_current:.6},\nanalytical: {analytical_current:.6}")
print()
k2 = np.pi/a # fermi wavevector, total filling
analytical_current2 = 4*q_e*t*np.sin(k2*a)*np.sin(delta_k*a)/(np.pi*hbar)
for n in N:
    numerical_current2 = current(-k2,k2,n)
    assert np.isclose(analytical_current,numerical_current)
    print(f"numerical: {numerical_current2:.6f},\nanalytical: {analytical_current2:.6f}")


























































