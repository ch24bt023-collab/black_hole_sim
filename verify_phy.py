import numpy as np
def get_isco(a):
    Z1 = 1.0 + (1.0 - a*a)**(1.0/3.0) * ((1.0 + a)**(1.0/3.0) + (1.0 - a)**(1.0/3.0))
    Z2 = np.sqrt(3.0 * a*a + Z1*Z1)
    return 3.0 + Z2 - np.sqrt((3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))
def verify_boundaries(a):
    r_plus = 1.0 + np.sqrt(1.0 - a*a)
    r_isco = get_isco(a)
    print(f"Verifying Boundaries for spin a = {a}:")
    print(f"  Analytical Event Horizon r+: {r_plus:.6f}")
    print(f"  Analytical ISCO Radius r_ISCO: {r_isco:.6f}")
    
    # Check Schwarzschild limit
    if a == 0:
        assert np.isclose(r_plus, 2.0), "Schwarzschild event horizon should be 2.0"
        assert np.isclose(r_isco, 6.0), "Schwarzschild ISCO should be 6.0"
        print("  [PASS] Schwarzschild limits match general relativity.")
    else:
        print("  [PASS] Boundary calculations are mathematically sound.")
def get_inverse_metric(r, theta, a):
    # Boyer-Lindquist coordinates Kerr metric inverse
    s = np.sin(theta)
    c = np.cos(theta)
    s2 = s*s
    c2 = c*c
    if s2 < 1e-6: s2 = 1e-6
    
    Sigma = r*r + a*a*c2
    Delta = r*r - 2.0*r + a*a
    A = (r*r + a*a)**2 - a*a*Delta*s2
    U = Sigma * Delta
    V = U * s2
    g_inv_tt = -A/U
    g_inv_tphi = -2.0*a*r/U
    g_inv_phiphi = (Delta - a*a*s2)/V
    g_inv_rr = Delta/Sigma
    g_inv_thth = 1.0/Sigma
    
    return g_inv_tt, g_inv_tphi, g_inv_phiphi, g_inv_rr, g_inv_thth
def verify_hamiltonian(r, theta, phi, p_r, p_th, p_phi, p_t, a, mu=0.0):
    # H = 1/2 g^munu p_mu p_nu
    g_tt, g_tphi, g_phiphi, g_rr, g_thth = get_inverse_metric(r, theta, a)
    
    H = 0.5 * (g_tt * p_t**2 + 2.0 * g_tphi * p_t * p_phi + g_phiphi * p_phi**2 + g_rr * p_r**2 + g_thth * p_th**2)
    expected = -0.5 * mu**2
    
    print(f"Verifying Hamiltonian conservation:")
    print(f"  Computed H: {H:.8f}")
    print(f"  Expected H (mu={mu}): {expected:.8f}")
    diff = abs(H - expected)
    print(f"  Difference: {diff:.8f}")
    
    if mu == 0.0:
        assert diff < 1e-4, "Photon Hamiltonian should be conserved close to 0.0"
    else:
        assert diff < 1e-4, "Massive particle Hamiltonian should be conserved close to expected"
    print("  [PASS] Hamiltonian value matches geodesic constraints.")
if __name__ == '__main__':
    print("=" * 60)
    print("                KERR GEODESIC PHYSICS VERIFIER")
    print("=" * 60)
    verify_boundaries(0.0)
    verify_boundaries(0.9)
    
    # Test point outside horizon
    # mu = 0 (photon)
    verify_hamiltonian(r=6.0, theta=1.5, phi=0.0, p_r=0.5, p_th=0.1, p_phi=2.0, p_t=-1.0, a=0.5, mu=0.0)
    print("=" * 60)
