import taichi as ti
import numpy as np
try:
    ti.init(arch=ti.gpu)
except Exception:
    ti.init(arch=ti.cpu)
    print("Running on CPU, expect lower FPS. Lower the particle count if it crawls.")
# --- SIMULATION CONFIGURATION ---
width = 1280
height = 800
aspect_ratio = width / height
# Resolution scaling for Ray Tracer performance (adjustable via GUI)
res_scale = ti.field(dtype=ti.f32, shape=())
res_scale[None] = 0.5  # Default to 0.5x resolution for smooth 30+ FPS ray tracing
# Particle system settings
num_particles = 40000
# Constants
M = 1.0  # Mass of black hole in natural units
G = 1.0
c = 1.0
# Fields for particles
particle_r = ti.field(dtype=ti.f32, shape=num_particles)
particle_theta = ti.field(dtype=ti.f32, shape=num_particles)
particle_phi = ti.field(dtype=ti.f32, shape=num_particles)
particle_pr = ti.field(dtype=ti.f32, shape=num_particles)
particle_pth = ti.field(dtype=ti.f32, shape=num_particles)
particle_pph = ti.field(dtype=ti.f32, shape=num_particles)  # L_z
particle_pt = ti.field(dtype=ti.f32, shape=num_particles)   # -E
particle_type = ti.field(dtype=ti.i32, shape=num_particles) # 0: disk, 1: jet
particle_color = ti.Vector.field(3, dtype=ti.f32, shape=num_particles)
# Color buffers
pixel_colors = ti.Vector.field(3, dtype=ti.f32, shape=(width, height))
ray_tracer_colors = ti.Vector.field(3, dtype=ti.f32, shape=(width, height))
# Interactive Mouse shepherding force
mouse_pos_3d = ti.Vector.field(3, dtype=ti.f32, shape=())
mouse_force_active = ti.field(dtype=ti.i32, shape=())
mouse_force_sign = ti.field(dtype=ti.f32, shape=())  # +1 for pull, -1 for push
mouse_pos_3d[None] = ti.Vector([0.0, 0.0, 0.0])
mouse_force_active[None] = 0
mouse_force_sign[None] = 1.0
# --- MATHEMATICAL CONSTANTS & FUNCTIONS ---
@ti.func
def hash12(p):
    x = ti.math.sin(p.dot(ti.Vector([127.1, 311.7]))) * 43758.5453123
    return x - ti.floor(x)
@ti.func
def hash13(p):
    x = ti.math.sin(p.dot(ti.Vector([127.1, 311.7, 74.7]))) * 43758.5453123
    return x - ti.floor(x)
@ti.func
def noise2d(p):
    i = ti.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a00 = hash12(i + ti.Vector([0.0, 0.0]))
    a10 = hash12(i + ti.Vector([1.0, 0.0]))
    a01 = hash12(i + ti.Vector([0.0, 1.0]))
    a11 = hash12(i + ti.Vector([1.0, 1.0]))
    lerp_x1 = a00 * (1 - u.x) + a10 * u.x
    lerp_x2 = a01 * (1 - u.x) + a11 * u.x
    return lerp_x1 * (1 - u.y) + lerp_x2 * u.y
@ti.func
def noise3d(p):
    i = ti.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)
    a000 = hash13(i + ti.Vector([0.0, 0.0, 0.0]))
    a100 = hash13(i + ti.Vector([1.0, 0.0, 0.0]))
    a010 = hash13(i + ti.Vector([0.0, 1.0, 0.0]))
    a110 = hash13(i + ti.Vector([1.0, 1.0, 0.0]))
    a001 = hash13(i + ti.Vector([0.0, 0.0, 1.0]))
    a101 = hash13(i + ti.Vector([1.0, 0.0, 1.0]))
    a011 = hash13(i + ti.Vector([0.0, 1.0, 1.0]))
    a111 = hash13(i + ti.Vector([1.0, 1.0, 1.0]))
    lerp_x00 = a000 * (1 - u.x) + a100 * u.x
    lerp_x10 = a010 * (1 - u.x) + a110 * u.x
    lerp_x01 = a001 * (1 - u.x) + a101 * u.x
    lerp_x11 = a011 * (1 - u.x) + a111 * u.x
    lerp_y0 = lerp_x00 * (1 - u.y) + lerp_x10 * u.y
    lerp_y1 = lerp_x01 * (1 - u.y) + lerp_x11 * u.y
    return lerp_y0 * (1 - u.z) + lerp_y1 * u.z
@ti.func
def fbm(p):
    val = 0.0
    amp = 0.5
    freq = 1.0
    for _ in range(3):
        if ti.static(p.n == 2):
            val += amp * noise2d(p * freq)
        else:
            val += amp * noise3d(p * freq)
        amp *= 0.5
        freq *= 2.0
    return val
@ti.func
def temp_to_color(T):
    # Curve fits for stellar / blackbody glow
    # Low T is red-orange, Mid T is yellow-white, High T is bright blue-white
    r = ti.math.tanh(T * 2.5)
    g = ti.math.tanh(T * 1.3)
    b = ti.math.tanh(T * 0.7)
    if T > 1.5:
        b += (T - 1.5) * 0.2
        g += (T - 1.5) * 0.05
    return ti.Vector([ti.min(r, 1.0), ti.min(g, 1.0), ti.min(b, 1.0)])
@ti.func
def get_starfield_color(theta, phi, grid_mode):
    # Procedural Starfield with nebula dust or coordinate grid overlay
    color = ti.Vector([0.0, 0.0, 0.0])
    
    x = ti.sin(theta) * ti.cos(phi)
    y = ti.sin(theta) * ti.sin(phi)
    z = ti.cos(theta)
    
    if grid_mode == 1:
        # Warped coordinate grid lines at infinity
        grid_width = 0.02
        lat_lines = ti.math.sin(theta * 18.0)
        lon_lines = ti.math.sin(phi * 24.0)
        if ti.abs(lat_lines) < grid_width or ti.abs(lon_lines) < grid_width:
            color = ti.Vector([0.0, 0.6, 1.0]) * 0.8
    else:
        # Procedural stars
        grid_scale = 150.0
        gp = ti.Vector([x, y, z]) * grid_scale
        grid_ip = ti.floor(gp)
        h = hash12(grid_ip.xy + grid_ip.z * 13.0)
        
        if h > 0.993:
            brightness = ((h - 0.993) / 0.007) ** 3.0
            temp_hash = hash12(grid_ip.xy - grid_ip.z * 7.0)
            col = ti.Vector([1.0, 1.0, 1.0])
            if temp_hash < 0.2:
                col = ti.Vector([1.0, 0.5, 0.3])  # Red Giant
            elif temp_hash > 0.8:
                col = ti.Vector([0.5, 0.7, 1.0])  # Blue Giant
            color = col * brightness * 1.5
            
        # Subtle dust nebula gas background
        neb_val = fbm(ti.Vector([x, y, z]) * 2.0)
        color += ti.Vector([0.08, 0.02, 0.12]) * neb_val
        
    return color
# --- GEODESIC CALCULATIONS ---
@ti.func
def get_isco_radius(a):
    # Bardeen, Press, and Teukolsky (1972) ISCO analytical calculation
    Z1 = 1.0 + (1.0 - a*a)**(1.0/3.0) * ((1.0 + a)**(1.0/3.0) + (1.0 - a)**(1.0/3.0))
    Z2 = ti.sqrt(3.0 * a*a + Z1*Z1)
    # Prograde circular orbit ISCO
    return 3.0 + Z2 - ti.sqrt((3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))

def get_isco_radius_py(a):
    # Bardeen, Press, and Teukolsky (1972) ISCO analytical calculation (Python version)
    Z1 = 1.0 + (1.0 - a*a)**(1.0/3.0) * ((1.0 + a)**(1.0/3.0) + (1.0 - a)**(1.0/3.0))
    Z2 = np.sqrt(3.0 * a*a + Z1*Z1)
    # Prograde circular orbit ISCO
    return 3.0 + Z2 - np.sqrt((3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))
@ti.func
def geodesic_deriv(Y, p_t, p_phi, a):
    # Numerical integration of Kerr metric geodesics using Hamiltonian system
    # Y = [r, theta, phi, t, p_r, p_theta]
    r = Y[0]
    theta = Y[1]
    # Y[2] is phi, Y[3] is t (coordinate time)
    p_r = Y[4]
    p_th = Y[5]
    s = ti.sin(theta)
    c = ti.cos(theta)
    s2 = s*s
    c2 = c*c
    if s2 < 1e-6:
        s2 = 1e-6
        s = ti.sqrt(s2)
    # Metric coordinates helper functions
    Sigma = r*r + a*a*c2
    Delta = r*r - 2.0*r + a*a
    A = (r*r + a*a)**2 - a*a*Delta*s2
    U = Sigma * Delta
    V = U * s2
    # Inverse metric terms (g^alphabeta)
    g_inv_tt = -A/U
    g_inv_tphi = -2.0*a*r/U
    g_inv_phiphi = (Delta - a*a*s2)/V
    g_inv_rr = Delta/Sigma
    g_inv_thth = 1.0/Sigma
    # Coordinate derivatives: dx^mu/dlambda = g^munu p_nu
    dr = g_inv_rr * p_r
    dtheta = g_inv_thth * p_th
    dphi = g_inv_phiphi * p_phi + g_inv_tphi * p_t
    dt = g_inv_tt * p_t + g_inv_tphi * p_phi
    # Analytical derivatives of the inverse metric with respect to r
    d_Sigma_dr = 2.0*r
    d_Delta_dr = 2.0*r - 2.0
    d_A_dr = 4.0*r*(r*r + a*a) - a*a*d_Delta_dr*s2
    d_U_dr = d_Sigma_dr*Delta + Sigma*d_Delta_dr
    d_V_dr = d_U_dr*s2
    dg_inv_tt_dr = -(d_A_dr*U - A*d_U_dr)/(U*U)
    dg_inv_tphi_dr = -2.0*a*(U - r*d_U_dr)/(U*U)
    dg_inv_phiphi_dr = (d_Delta_dr*V - (Delta - a*a*s2)*d_V_dr)/(V*V)
    dg_inv_rr_dr = (d_Delta_dr*Sigma - Delta*d_Sigma_dr)/(Sigma*Sigma)
    dg_inv_thth_dr = -d_Sigma_dr/(Sigma*Sigma)
    # Analytical derivatives of the inverse metric with respect to theta
    d_c2_dth = -2.0*s*c
    d_s2_dth = 2.0*s*c
    d_Sigma_dth = a*a*d_c2_dth
    d_A_dth = -a*a*Delta*d_s2_dth
    d_U_dth = d_Sigma_dth*Delta
    d_V_dth = d_U_dth*s2 + U*d_s2_dth
    dg_inv_tt_dth = -(d_A_dth*U - A*d_U_dth)/(U*U)
    dg_inv_tphi_dth = 2.0*a*r*d_U_dth/(U*U)
    dg_inv_phiphi_dth = (-a*a*d_s2_dth*V - (Delta - a*a*s2)*d_V_dth)/(V*V)
    dg_inv_rr_dth = -Delta*d_Sigma_dth/(Sigma*Sigma)
    dg_inv_thth_dth = -d_Sigma_dth/(Sigma*Sigma)
    # Momentum derivatives: dp_i/dlambda = -1/2 (g^munu)_i p_mu p_nu
    dp_r = -0.5 * (dg_inv_tt_dr * p_t**2 + 2.0 * dg_inv_tphi_dr * p_t * p_phi +
                   dg_inv_phiphi_dr * p_phi**2 + dg_inv_rr_dr * p_r**2 +
                   dg_inv_thth_dr * p_th**2)
    dp_th = -0.5 * (dg_inv_tt_dth * p_t**2 + 2.0 * dg_inv_tphi_dth * p_t * p_phi +
                    dg_inv_phiphi_dth * p_phi**2 + dg_inv_rr_dth * p_r**2 +
                    dg_inv_thth_dth * p_th**2)
    return ti.Vector([dr, dtheta, dphi, dt, dp_r, dp_th])
# --- GEODESIC RAY TRACER ---
@ti.kernel
def render_ray_tracer(cam_r: ti.f32, cam_th: ti.f32, cam_ph: ti.f32,
                      cam_yaw: ti.f32, cam_pitch: ti.f32, a: ti.f32,
                      fov_scale: ti.f32, time_param: ti.f32,
                      show_jets: ti.i32, show_grid: ti.i32, hawking_enabled: ti.i32):
    
    r_plus = 1.0 + ti.sqrt(1.0 - a*a)
    r_ISCO = get_isco_radius(a)
    
    # Scale resolution to speed up tracing (0.5x means we render every 2x2 block)
    scale = res_scale[None]
    r_in = r_ISCO
    r_out = 16.0
    
    # Calculate local camera tetrad (stationary observer in rotating frame / LNRF)
    Sigma_c = cam_r*cam_r + a*a*ti.cos(cam_th)**2
    Delta_c = cam_r*cam_r - 2.0*cam_r + a*a
    A_c = (cam_r*cam_r + a*a)**2 - a*a*Delta_c*ti.sin(cam_th)**2
    # Orthonormal tetrad vectors (covariant representation)
    e_0_t = ti.sqrt(A_c / (Sigma_c * Delta_c))
    e_0_ph = 2.0*a*cam_r / ti.sqrt(A_c * Sigma_c * Delta_c)
    e_1_r = ti.sqrt(Sigma_c / Delta_c)
    e_2_th = ti.sqrt(Sigma_c)
    e_3_ph = ti.sqrt(A_c) * ti.sin(cam_th) / ti.sqrt(Sigma_c)
    
    # Camera rotations (yaw/pitch offsets)
    cos_y = ti.cos(cam_yaw)
    sin_y = ti.sin(cam_yaw)
    cos_p = ti.cos(cam_pitch)
    sin_p = ti.sin(cam_pitch)
    for i, j in ray_tracer_colors:
        # Downscale rendering for performance, skip pixels based on scale
        pi = int(i * scale)
        pj = int(j * scale)
        if (i - int(pi / scale) > 0.5) or (j - int(pj / scale) > 0.5):
            continue
            
        # Coordinates in screen space
        u = (i - width * 0.5) / (height * 0.5) * aspect_ratio * fov_scale
        v = (j - height * 0.5) / (height * 0.5) * fov_scale
        
        # Ray direction in observer's local frame
        L = ti.sqrt(1.0 + u*u + v*v)
        p_0_local = 1.0
        p_1_local = -1.0 / L  # Outwards along radial vector
        p_2_local = -v / L   # Upwards polar vector
        p_3_local = u / L    # Azimuthal vector
        
        # Apply camera pitch & yaw rotation to local momentum vectors
        p1_rot1 = p_1_local * cos_y - p_3_local * sin_y
        p3_rot1 = p_1_local * sin_y + p_3_local * cos_y
        
        p_1_rot = p1_rot1 * cos_p - p_2_local * sin_p
        p_2_rot = p1_rot1 * sin_p + p_2_local * cos_p
        p_3_rot = p3_rot1
        # Transform local momentum (tetrad frame) to coordinates frame
        p_t = -e_0_t * p_0_local
        p_r = p_1_rot / e_1_r
        p_th = p_2_rot / e_2_th
        p_phi = e_0_ph * p_0_local + p_3_rot / e_3_ph
        # Set conserved quantities of motion
        E = -p_t
        L_z = p_phi
        # Initial Ray State
        r = cam_r
        theta = cam_th
        phi = cam_ph
        t = 0.0
        r_prev = r
        theta_prev = theta
        phi_prev = phi
        color_accum = ti.Vector([0.0, 0.0, 0.0])
        alpha_accum = 0.0
        steps = 0
        h_base = 0.18  # Integration step size
        
        # Geodesic ray integration loop (backward in time)
        while steps < 120 and alpha_accum < 0.98:
            r_prev = r
            theta_prev = theta
            phi_prev = phi
            # Near the horizon, make integration steps smaller for precision
            h = h_base * ti.max(r - 0.95 * r_plus, 0.06)
            # RK4 Integration steps
            Y = ti.Vector([r, theta, phi, t, p_r, p_th])
            k1 = geodesic_deriv(Y, -E, L_z, a)
            k2 = geodesic_deriv(Y + 0.5 * h * k1, -E, L_z, a)
            k3 = geodesic_deriv(Y + 0.5 * h * k2, -E, L_z, a)
            k4 = geodesic_deriv(Y + h * k3, -E, L_z, a)
            Y += (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
            r = Y[0]
            theta = Y[1]
            phi = Y[2]
            t = Y[3]
            p_r = Y[4]
            p_th = Y[5]
            # Reflection at poles to avoid Boyer-Lindquist coordinate singularity
            if theta < 1e-4:
                theta = 1e-4
                p_th = -p_th
            elif theta > ti.math.pi - 1e-4:
                theta = ti.math.pi - 1e-4
                p_th = -p_th
            phi = phi % (2.0 * ti.math.pi)
            # Check Event Horizon capture
            if r <= r_plus + 0.02:
                if hawking_enabled == 1:
                    # Faint quantum radiation glow
                    glow = ti.exp(-(r - r_plus) / 0.1) * 0.4
                    color_accum += (1.0 - alpha_accum) * glow * ti.Vector([0.6, 0.3, 1.0])
                alpha_accum = 1.0
                break
            # Check Accretion Disk plane crossing
            if (theta_prev - ti.math.pi/2.0) * (theta - ti.math.pi/2.0) < 0.0:
                frac = (ti.math.pi/2.0 - theta_prev) / (theta - theta_prev + 1e-8)
                frac = ti.max(0.0, ti.min(1.0, frac))
                r_int = r_prev + frac * (r - r_prev)
                phi_int = phi_prev + frac * (phi - phi_prev)
                phi_int = phi_int % (2.0 * ti.math.pi)
                if r_in <= r_int <= r_out:
                    # Accretion Disk Physics Model
                    Omega = 1.0 / (r_int**1.5 + a)
                    Sigma_d = r_int * r_int
                    Delta_d = r_int * r_int - 2.0 * r_int + a * a
                    A_d = (r_int*r_int + a*a)**2 - a*a*Delta_d
                    g_tt_d = -(1.0 - 2.0 / r_int)
                    g_tphi_d = -2.0 * a / r_int
                    g_phiphi_d = A_d / Sigma_d
                    # Proper velocity denominator
                    denom = -(g_tt_d + 2.0 * Omega * g_tphi_d + Omega*Omega * g_phiphi_d)
                    
                    # Compute Doppler redshift/blueshift factor
                    l = L_z / (E + 1e-8)
                    g_factor = ti.sqrt(ti.max(denom, 1e-6)) / (1.0 - Omega * l + 1e-8)
                    # Temperature gradient (Novikov-Thorne disk model profile)
                    T_emit = 0.0
                    if r_int > r_ISCO:
                        T_emit = 1.8 * (r_ISCO / r_int)**0.75 * (1.0 - ti.sqrt(r_ISCO / r_int))**0.25
                    # Relativistic Doppler and gravitational shift on emission
                    T_obs = g_factor * T_emit
                    # Procedural differential plasma turbulence
                    rotation_angle = phi_int - time_param * (1.0 / (r_int**1.5 + 1e-3))
                    noise_coord = ti.Vector([r_int * 1.5, rotation_angle * 12.0])
                    density = 0.25 + 0.75 * fbm(noise_coord)
                    # Relativistic Doppler beaming boosts intensity by g^4
                    I_obs = 1.5 * (T_emit**4) * (g_factor**4) * density
                    col_rgb = temp_to_color(T_obs)
                    # Visual opacity of plasma disk
                    alpha = 0.65 * density * ti.exp(-(r_int - r_ISCO) / 6.0)
                    color_accum += (1.0 - alpha_accum) * I_obs * col_rgb
                    alpha_accum += (1.0 - alpha_accum) * alpha
            # Check Relativistic Jets volume emission (cylinder along rotation axis)
            if show_jets == 1:
                dist_z = r * ti.sin(theta)
                z_coord = r * ti.cos(theta)
                if dist_z < 1.6 and r > r_plus:
                    jet_density = ti.exp(-dist_z / 0.6) * ti.exp(-ti.abs(z_coord) / 12.0)
                    
                    # Doppler beaming of jet plasma moving at v = 0.85c
                    beta_jet = 0.85
                    gamma_jet = 1.0 / ti.sqrt(1.0 - beta_jet**2)
                    cos_i = ti.cos(cam_th)  # Camera angle relative to jet axis
                    sign_z = 1.0 if z_coord > 0.0 else -1.0
                    g_jet = 1.0 / (gamma_jet * (1.0 - sign_z * beta_jet * cos_i + 1e-5))
                    jet_col = ti.Vector([0.3, 0.55, 1.0]) * (g_jet**3.5) * jet_density
                    jet_opacity = 0.04 * jet_density * h
                    
                    color_accum += (1.0 - alpha_accum) * jet_col
                    alpha_accum += (1.0 - alpha_accum) * jet_opacity
            # Check Escape to infinity
            if r >= 35.0:
                star_color = get_starfield_color(theta, phi, show_grid)
                color_accum += (1.0 - alpha_accum) * star_color
                alpha_accum = 1.0
                break
            steps += 1
        ray_tracer_colors[i, j] = color_accum
# --- INTERPOLATE DOWN-SCALED RAY TRACER BUFFER ---
@ti.kernel
def upscale_ray_tracer_buffer():
    scale = res_scale[None]
    for i, j in pixel_colors:
        # Nearest downscaled pixel coordinates
        pi = int(i * scale) / scale
        pj = int(j * scale) / scale
        
        # Sample surrounding grid to bilinear interpolate
        c_i = int(pi)
        c_j = int(pj)
        
        # Clamp to screen bounds
        x0 = ti.max(0, ti.min(width - 1, c_i))
        x1 = ti.max(0, ti.min(width - 1, c_i + int(1.0 / scale)))
        y0 = ti.max(0, ti.min(height - 1, c_j))
        y1 = ti.max(0, ti.min(height - 1, c_j + int(1.0 / scale)))
        
        tx = (i - x0) / ti.max(x1 - x0, 1.0)
        ty = (j - y0) / ti.max(y1 - y0, 1.0)
        
        c00 = ray_tracer_colors[x0, y0]
        c10 = ray_tracer_colors[x1, y0]
        c01 = ray_tracer_colors[x0, y1]
        c11 = ray_tracer_colors[x1, y1]
        
        lerp_x1 = c00 * (1.0 - tx) + c10 * tx
        lerp_x2 = c01 * (1.0 - tx) + c11 * tx
        pixel_colors[i, j] = lerp_x1 * (1.0 - ty) + lerp_x2 * ty
# --- PARTICLE ACCRETION SYSTEM ---
@ti.kernel
def init_particles(a: ti.f32):
    r_ISCO = get_isco_radius(a)
    for i in range(num_particles):
        # 80% disk particles, 20% polar jet particles
        if ti.random() < 0.8:
            particle_type[i] = 0
            r = r_ISCO + ti.random() * 12.0
            theta = ti.math.pi / 2.0 + (ti.random() - 0.5) * 0.08  # Slighly thick disk
            phi = ti.random() * 2.0 * ti.math.pi
            
            # Keplerian circular orbit parameters
            Omega = 1.0 / (r**1.5 + a)
            Sigma = r*r + a*a*ti.cos(theta)**2
            Delta = r*r - 2.0*r + a*a
            A = (r*r + a*a)**2 - a*a*Delta*ti.sin(theta)**2
            
            g_tt = -(1.0 - 2.0 / r)
            g_tphi = -2.0 * a / r
            g_phiphi = A / Sigma
            
            denom = -(g_tt + 2.0 * Omega * g_tphi + Omega*Omega * g_phiphi)
            u_t = 1.0 / ti.sqrt(ti.max(denom, 1e-6))
            
            p_t = g_tt * u_t + g_tphi * (Omega * u_t)
            p_phi = g_tphi * u_t + g_phiphi * (Omega * u_t)
            
            particle_r[i] = r
            particle_theta[i] = theta
            particle_phi[i] = phi
            particle_pr[i] = 0.0
            particle_pth[i] = 0.0
            particle_pph[i] = p_phi
            particle_pt[i] = p_t
            
            # Color disk particle by temperature gradient
            T_emit = (r_ISCO / r)**0.75
            particle_color[i] = temp_to_color(T_emit * 1.5)
        else:
            particle_type[i] = 1
            # Polar jets
            r = 1.2 + ti.random() * 1.5
            theta = ti.random() * 0.12 if ti.random() < 0.5 else ti.math.pi - ti.random() * 0.12
            phi = ti.random() * 2.0 * ti.math.pi
            
            # Outward high velocity along jet axis
            particle_r[i] = r
            particle_theta[i] = theta
            particle_phi[i] = phi
            
            particle_pr[i] = 1.5 * (1.0 if theta < 0.5 else -1.0)
            particle_pth[i] = -0.2 if theta < 0.5 else 0.2
            particle_pph[i] = 0.0
            
            Sigma = r*r + a*a*ti.cos(theta)**2
            Delta = r*r - 2.0*r + a*a
            g_tt = -(1.0 - 2.0*r/Sigma)
            g_rr = Sigma / Delta
            g_thth = Sigma
            
            p_t = -ti.sqrt(1.0 + g_rr * particle_pr[i]**2 + g_thth * particle_pth[i]**2) / ti.sqrt(-g_tt + 1e-5)
            particle_pt[i] = p_t
            
            particle_color[i] = ti.Vector([0.3, 0.6, 1.0])  # Cyan jet color
@ti.kernel
def update_particles(dt: ti.f32, a: ti.f32, viscosity: ti.f32, jet_speed: ti.f32):
    r_ISCO = get_isco_radius(a)
    r_plus = 1.0 + ti.sqrt(1.0 - a*a)
    
    for i in range(num_particles):
        r = particle_r[i]
        theta = particle_theta[i]
        phi = particle_phi[i]
        p_r = particle_pr[i]
        p_th = particle_pth[i]
        p_phi = particle_pph[i]
        p_t = particle_pt[i]
        
        # Re-initialize absorbed particles
        if r <= r_plus + 0.04 or r > 24.0 or ti.math.isnan(r):
            # Spawn disk particle
            if particle_type[i] == 0:
                r = r_ISCO + ti.random() * 12.0
                theta = ti.math.pi / 2.0 + (ti.random() - 0.5) * 0.08
                phi = ti.random() * 2.0 * ti.math.pi
                
                Omega = 1.0 / (r**1.5 + a)
                Sigma = r*r + a*a*ti.cos(theta)**2
                Delta = r*r - 2.0*r + a*a
                g_tt = -(1.0 - 2.0 / r)
                g_tphi = -2.0 * a / r
                g_phiphi = ((r*r + a*a)**2 - a*a*Delta*ti.sin(theta)**2) / Sigma
                
                denom = -(g_tt + 2.0 * Omega * g_tphi + Omega*Omega * g_phiphi)
                u_t = 1.0 / ti.sqrt(ti.max(denom, 1e-6))
                
                p_t = g_tt * u_t + g_tphi * (Omega * u_t)
                p_phi = g_tphi * u_t + g_phiphi * (Omega * u_t)
                
                particle_r[i] = r
                particle_theta[i] = theta
                particle_phi[i] = phi
                particle_pr[i] = 0.0
                particle_pth[i] = 0.0
                particle_pph[i] = p_phi
                particle_pt[i] = p_t
            else:
                # Jet particle
                r = r_plus + 0.1
                theta = ti.random() * 0.12 if ti.random() < 0.5 else ti.math.pi - ti.random() * 0.12
                phi = ti.random() * 2.0 * ti.math.pi
                
                particle_r[i] = r
                particle_theta[i] = theta
                particle_phi[i] = phi
                
                # Launch speed
                particle_pr[i] = (jet_speed * 1.5)
                particle_pth[i] = -0.2 if theta < 0.5 else 0.2
                particle_pph[i] = 0.0
                
                Sigma = r*r + a*a*ti.cos(theta)**2
                Delta = r*r - 2.0*r + a*a
                g_tt = -(1.0 - 2.0*r/Sigma)
                g_rr = Sigma / Delta
                g_thth = Sigma
                
                p_t = -ti.sqrt(1.0 + g_rr * particle_pr[i]**2 + g_thth * particle_pth[i]**2) / ti.sqrt(-g_tt + 1e-5)
                particle_pt[i] = p_t
        else:
            # Integrate equations of motion (timelike geodesics) using RK4
            Y = ti.Vector([r, theta, phi, 0.0, p_r, p_th])
            h = dt * 0.6
            
            k1 = geodesic_deriv(Y, p_t, p_phi, a)
            k2 = geodesic_deriv(Y + 0.5 * h * k1, p_t, p_phi, a)
            k3 = geodesic_deriv(Y + 0.5 * h * k2, p_t, p_phi, a)
            k4 = geodesic_deriv(Y + h * k3, p_t, p_phi, a)
            Y += (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
            
            r = Y[0]
            theta = Y[1]
            phi = Y[2]
            p_r = Y[4]
            p_th = Y[5]
            
            # Polar boundary reflections
            if theta < 1e-4:
                theta = 1e-4
                p_th = -p_th
            elif theta > ti.math.pi - 1e-4:
                theta = ti.math.pi - 1e-4
                p_th = -p_th
                
            phi = phi % (2.0 * ti.math.pi)
            
            # Interactive Mouse gravity force
            # Project mouse vector onto particle in Cartesian coordinates
            if mouse_force_active[None] == 1 and particle_type[i] == 0:
                # Convert particle to Cartesian
                px = ti.sqrt(r*r + a*a) * ti.sin(theta) * ti.cos(phi)
                py = ti.sqrt(r*r + a*a) * ti.sin(theta) * ti.sin(phi)
                pz = r * ti.cos(theta)
                p_cart = ti.Vector([px, py, pz])
                
                # Force direction
                dist_v = mouse_pos_3d[None] - p_cart
                dist_sq = dist_v.norm_sqr() + 0.2
                dist_n = dist_v.normalized()
                
                # Gravity pull/push
                force = mouse_force_sign[None] * 40.0 * dist_n / dist_sq
                
                # Add to momentum (Cartesian project to Boyer-Lindquist coords)
                # Simple approximation: modify velocities directly
                p_r += force.dot(ti.Vector([ti.cos(phi), ti.sin(phi), 0.0])) * dt * 3.0
                p_phi += force.dot(ti.Vector([-ti.sin(phi), ti.cos(phi), 0.0])) * dt * r * 3.0
            
            # Accretion Viscosity (gas loses angular momentum and slowly spirals in)
            if particle_type[i] == 0:
                # Apply friction force to p_phi (angular momentum) and p_r
                p_phi *= (1.0 - viscosity * dt * 0.1)
                p_r -= viscosity * 0.05 * dt
            
            # Save updated states
            particle_r[i] = r
            particle_theta[i] = theta
            particle_phi[i] = phi
            particle_pr[i] = p_r
            particle_pth[i] = p_th
            particle_pph[i] = p_phi
# --- LENSE-PROJECT PARTICLES ONTO SCREEN ---
@ti.kernel
def render_particles(cam_r: ti.f32, cam_th: ti.f32, cam_ph: ti.f32,
                     cam_yaw: ti.f32, cam_pitch: ti.f32, a: ti.f32,
                     fov_scale: ti.f32, intensity: ti.f32):
    
    r_plus = 1.0 + ti.sqrt(1.0 - a*a)
    
    # Camera position in Cartesian space
    x_c = ti.sqrt(cam_r*cam_r + a*a) * ti.sin(cam_th) * ti.cos(cam_ph)
    y_c = ti.sqrt(cam_r*cam_r + a*a) * ti.sin(cam_th) * ti.sin(cam_ph)
    z_c = cam_r * ti.cos(cam_th)
    cam_pos = ti.Vector([x_c, y_c, z_c])
    
    # Orthonormal camera frame
    look_at = ti.Vector([0.0, 0.0, 0.0])
    fwd = (look_at - cam_pos).normalized()
    up_world = ti.Vector([0.0, 0.0, 1.0])
    right = fwd.cross(up_world).normalized()
    up = right.cross(fwd).normalized()
    
    # Yaw and pitch rotation offsets
    cos_y = ti.cos(cam_yaw)
    sin_y = ti.sin(cam_yaw)
    cos_p = ti.cos(cam_pitch)
    sin_p = ti.sin(cam_pitch)
    
    fwd_rot = fwd * cos_y + right * sin_y
    right_rot = right * cos_y - fwd * sin_y
    
    fwd_final = fwd_rot * cos_p + up * sin_p
    up_final = up * cos_p - fwd_rot * sin_p
    right_final = right_rot
    
    f = 1.0 / fov_scale
    C_lens = 2.4 / cam_r  # Gravitational lensing strength
    d_shadow = 4.8 / cam_r # Screen size of Event Horizon shadow
    for i in range(num_particles):
        r = particle_r[i]
        theta = particle_theta[i]
        phi = particle_phi[i]
        
        if r <= r_plus + 0.02:
            continue
            
        # Convert particle coordinate to Cartesian
        px = ti.sqrt(r*r + a*a) * ti.sin(theta) * ti.cos(phi)
        py = ti.sqrt(r*r + a*a) * ti.sin(theta) * ti.sin(phi)
        pz = r * ti.cos(theta)
        p_pos = ti.Vector([px, py, pz])
        
        # Position relative to camera local frame
        D = p_pos - cam_pos
        x_l = D.dot(right_final)
        y_l = D.dot(up_final)
        z_l = D.dot(fwd_final)
        
        # If particle is in front of camera
        if z_l > 0.1:
            u = x_l / z_l * f
            v = y_l / z_l * f
            
            d_sq = u*u + v*v
            d = ti.sqrt(d_sq)
            
            # Apply analytical lensing to map positions
            # Primary image
            scale_prim = (d + ti.sqrt(d_sq + 4.0 * C_lens)) / (2.0 * d + 1e-8)
            u_prim = u * scale_prim
            v_prim = v * scale_prim
            d_prim = ti.sqrt(u_prim*u_prim + v_prim*v_prim)
            
            # Secondary image
            scale_sec = (d - ti.sqrt(d_sq + 4.0 * C_lens)) / (2.0 * d + 1e-8)
            u_sec = u * scale_sec
            v_sec = v * scale_sec
            d_sec = ti.sqrt(u_sec*u_sec + v_sec*v_sec)
            
            # Spaghettification factor (tidal stretching near the black hole)
            # Stretches the rendering along the radial projection vector
            stretch = 1.0 + 15.0 * (1.0 / (r * r + 1e-3))**1.5
            col = particle_color[i] * intensity
            
            # Render Primary Image
            if d_prim > d_shadow:
                du = u_prim / (d_prim + 1e-8)
                dv = v_prim / (d_prim + 1e-8)
                
                streak = int(stretch)
                for step in range(-streak, streak + 1):
                    offset_u = du * float(step) * 0.0015
                    offset_v = dv * float(step) * 0.0015
                    
                    scr_x = int(((u_prim + offset_u) / aspect_ratio + 1.0) * width * 0.5)
                    scr_y = int(((v_prim + offset_v) + 1.0) * height * 0.5)
                    
                    if 0 <= scr_x < width and 0 <= scr_y < height:
                        fade = 1.0 - ti.abs(float(step)) / float(streak + 1)
                        pixel_colors[scr_x, scr_y] += col * fade * 0.5
                        
            # Render Secondary Image (inverted inside Einstein ring)
            if d_sec > d_shadow:
                du = u_sec / (d_sec + 1e-8)
                dv = v_sec / (d_sec + 1e-8)
                
                streak = int(stretch * 0.5)
                for step in range(-streak, streak + 1):
                    offset_u = du * float(step) * 0.0015
                    offset_v = dv * float(step) * 0.0015
                    
                    scr_x = int(((u_sec + offset_u) / aspect_ratio + 1.0) * width * 0.5)
                    scr_y = int(((v_sec + offset_v) + 1.0) * height * 0.5)
                    
                    if 0 <= scr_x < width and 0 <= scr_y < height:
                        fade = (1.0 - ti.abs(float(step)) / float(streak + 1)) * 0.3
                        pixel_colors[scr_x, scr_y] += col * fade * 0.5
# --- INTERACTIVE MOUSE INTERACTION HINTS ---
@ti.kernel
def set_mouse_interaction(mouse_x: ti.f32, mouse_y: ti.f32, is_active: ti.i32,
                           sign: ti.f32, cam_r: ti.f32, cam_th: ti.f32, cam_ph: ti.f32,
                           cam_yaw: ti.f32, cam_pitch: ti.f32, fov_scale: ti.f32, a: ti.f32):
    
    mouse_force_active[None] = is_active
    mouse_force_sign[None] = sign
    
    if is_active == 1:
        # Convert camera to Cartesian coordinates
        x_c = ti.sqrt(cam_r*cam_r + a*a) * ti.sin(cam_th) * ti.cos(cam_ph)
        y_c = ti.sqrt(cam_r*cam_r + a*a) * ti.sin(cam_th) * ti.sin(cam_ph)
        z_c = cam_r * ti.cos(cam_th)
        cam_pos = ti.Vector([x_c, y_c, z_c])
        
        # Camera look axes
        look_at = ti.Vector([0.0, 0.0, 0.0])
        fwd = (look_at - cam_pos).normalized()
        up_world = ti.Vector([0.0, 0.0, 1.0])
        right = fwd.cross(up_world).normalized()
        up = right.cross(fwd).normalized()
        
        cos_y = ti.cos(cam_yaw)
        sin_y = ti.sin(cam_yaw)
        cos_p = ti.cos(cam_pitch)
        sin_p = ti.sin(cam_pitch)
        
        fwd_rot = fwd * cos_y + right * sin_y
        right_rot = right * cos_y - fwd * sin_y
        fwd_final = fwd_rot * cos_p + up * sin_p
        up_final = up * cos_p - fwd_rot * sin_p
        right_final = right_rot
        
        # Screen position in camera frame
        u = (mouse_x - 0.5) * 2.0 * aspect_ratio * fov_scale
        v = (mouse_y - 0.5) * 2.0 * fov_scale
        
        # Formulate ray direction vector
        ray_dir = (right_final * u + up_final * v + fwd_final).normalized()
        
        # Find intersection point with equatorial plane (z = 0)
        # cam_pos.z + d * ray_dir.z = 0  =>  d = -cam_pos.z / ray_dir.z
        if ti.abs(ray_dir.z) > 1e-4:
            d = -cam_pos.z / ray_dir.z
            if d > 0.0:
                mouse_pos_3d[None] = cam_pos + d * ray_dir
# --- STARTUP PRINT INSTRUCTIONS ---
def print_controls():
    print("=" * 60)
    print("      KERR BLACK HOLE RELATIVISTIC PHYSICS SIMULATION")
    print("=" * 60)
    print("  Interactive Keyboard Controls:")
    print("    [SPACE]   : Pause / Resume physics clock")
    print("    [R]       : Reset particle distribution")
    print("    [UP] / [DOWN] : Speed up / Slow down physics time")
    print("    [W] / [S] : Tilt camera pitch (up / down)")
    print("    [A] / [D] : Orbit camera yaw (left / right)")
    print("    [I] / [O] : Zoom in / Zoom out")
    print("  Interactive Mouse Shepherding:")
    print("    [Left-Click + Drag]  : Spawn attractive gravitational well")
    print("    [Right-Click + Drag] : Spawn repulsive gravity repulsion")
    print("=" * 60)
# --- APPLICATION ENTRY POINT ---
def main():
    print_controls()
    
    # Initialize fields
    init_particles(0.6)  # Default black hole spin a = 0.6
    
    # Camera Boyer-Lindquist variables
    cam_r = 16.0
    cam_th = 1.35  # Look from slightly above the accretion disk equatorial plane
    cam_ph = 0.0
    
    # Look angles offset
    cam_yaw = 0.0
    cam_pitch = 0.0
    fov_scale = 0.55
    
    # Simulation clock and state
    paused = False
    time_param = 0.0
    dt_val = 0.04
    
    # Initialize GUI GGUI window
    window = ti.ui.Window("Rotating Kerr Black Hole Simulation", (width, height))
    canvas = window.get_canvas()
    gui = window.get_gui()
    
    # GUI parameters (binding values)
    spin_param = 0.6
    viscosity = 0.15
    jet_speed = 0.85
    show_jets = True
    show_grid = False
    hawking_enabled = False
    enable_ray_tracer = True
    enable_particles = True
    res_scale_idx = 1  # 0.5x
    res_scales = [0.25, 0.5, 0.75, 1.0]
    
    # Camera modes
    cam_mode_idx = 0  # 0: Distant, 1: Orbiting, 2: Free-fall, 3: Hovering
    cam_modes = ["Distant Observer", "Orbiting Spacecraft", "Free-fall", "Hovering Near Event Horizon"]
    
    free_fall_r = 25.0
    hover_r = 3.5
    
    while window.running:
        # --- KEYBOARD CONTROLS PROCESSING ---
        if window.get_event(ti.ui.PRESS):
            event = window.event
            if event.key == ti.ui.SPACE:
                paused = not paused
            elif event.key == 'r' or event.key == 'R':
                init_particles(spin_param)
            elif event.key == ti.ui.UP:
                dt_val = min(dt_val * 1.5, 0.2)
            elif event.key == ti.ui.DOWN:
                dt_val = max(dt_val / 1.5, 0.005)
                
        # Camera orbital adjustments
        if window.is_pressed('a') or window.is_pressed('A'):
            cam_ph -= 0.02
        if window.is_pressed('d') or window.is_pressed('D'):
            cam_ph += 0.02
        if window.is_pressed('w') or window.is_pressed('W'):
            cam_th = min(max(cam_th - 0.02, 0.02), ti.math.pi - 0.02)
        if window.is_pressed('s') or window.is_pressed('S'):
            cam_th = min(max(cam_th + 0.02, 0.02), ti.math.pi - 0.02)
        if window.is_pressed('i') or window.is_pressed('I'):
            cam_r = max(cam_r - 0.2, 3.0)
        if window.is_pressed('o') or window.is_pressed('O'):
            cam_r = min(cam_r + 0.2, 30.0)
        # --- CAMERA MODES GEODESICS ---
        # 1. Orbiting Spacecraft
        if cam_mode_idx == 1:
            if not paused:
                # Keplerian orbit velocity at cam_r
                Omega_cam = 1.0 / (cam_r**1.5 + spin_param)
                cam_ph += Omega_cam * dt_val * 1.2
            
        # 2. Free-fall camera
        elif cam_mode_idx == 2:
            if not paused:
                # Geodesic proper time free fall towards singularity
                r_plus = 1.0 + np.sqrt(1.0 - spin_param**2)
                free_fall_r -= dt_val * np.sqrt(2.0 / free_fall_r)
                if free_fall_r <= r_plus + 0.05:
                    # Reset free fall when singularity is reached
                    free_fall_r = 25.0
                cam_r = free_fall_r
                
        # 3. Hovering camera close to horizon
        elif cam_mode_idx == 3:
            r_plus = 1.0 + np.sqrt(1.0 - spin_param**2)
            hover_r = r_plus + 1.2
            cam_r = hover_r
            
        # --- MOUSE INTERACTIVE PULL PROCESSING ---
        mouse_active = 0
        mouse_sign = 1.0
        if window.is_pressed(ti.ui.LMB):
            mouse_active = 1
            mouse_sign = 1.0
        elif window.is_pressed(ti.ui.RMB):
            mouse_active = 1
            mouse_sign = -1.0
            
        if mouse_active == 1:
            m_pos = window.get_cursor_pos()
            set_mouse_interaction(m_pos[0], m_pos[1], mouse_active, mouse_sign,
                                   cam_r, cam_th, cam_ph, cam_yaw, cam_pitch,
                                   fov_scale, spin_param)
        else:
            mouse_force_active[None] = 0
        # --- PHYSICS SIMULATION TICK ---
        if not paused:
            update_particles(dt_val, spin_param, viscosity, jet_speed)
            time_param += dt_val
        # --- RAY TRACER BACKGROUND RENDERING ---
        if enable_ray_tracer:
            res_scale[None] = res_scales[res_scale_idx]
            render_ray_tracer(cam_r, cam_th, cam_ph, cam_yaw, cam_pitch, spin_param,
                              fov_scale, time_param, int(show_jets), int(show_grid), int(hawking_enabled))
            upscale_ray_tracer_buffer()
        else:
            # Clear color buffer to near black
            pixel_colors.fill(ti.Vector([0.01, 0.005, 0.025]))
        # --- OVERLAY DENSE ACCRETING PARTICLES ---
        if enable_particles:
            render_particles(cam_r, cam_th, cam_ph, cam_yaw, cam_pitch, spin_param,
                             fov_scale, 1.0)
        # Present color buffer on screen canvas
        canvas.set_image(pixel_colors)
        
        # --- GUI PANEL DETAILS ---
        gui.begin("General Relativity Settings", 0.02, 0.02, 0.35, 0.58)
        
        # Black Hole Info display
        r_plus = 1.0 + np.sqrt(1.0 - spin_param**2)
        r_ISCO = get_isco_radius_py(spin_param)
        gui.text("Metrics & Boundaries:")
        gui.text(f"  Event Horizon r+: {r_plus:.4f}")
        gui.text(f"  ISCO Orbit Radius: {r_ISCO:.4f}")
        
        # Relativistic Dilation display
        Sigma_c = cam_r**2 + spin_param**2 * np.cos(cam_th)**2
        g_tt_c = -(1.0 - 2.0 * cam_r / Sigma_c)
        redshift = 0.0
        dilation = 1.0
        if g_tt_c < 0:
            dilation = 1.0 / np.sqrt(-g_tt_c)
            redshift = dilation - 1.0
        gui.text(f"  Gravitational Redshift z: {redshift:.4f}")
        gui.text(f"  Time Dilation dt/dtau: {dilation:.4f}")
        
        gui.text("")
        gui.text("Physics Adjustments:")
        
        # Spacetime adjustments
        old_spin = spin_param
        spin_param = gui.slider_float("Spin Parameter (a)", spin_param, 0.0, 0.998)
        if spin_param != old_spin:
            # Reinit particles if spin is adjusted to keep orbit values aligned
            init_particles(spin_param)
            
        viscosity = gui.slider_float("Disk Viscosity", viscosity, 0.0, 0.5)
        jet_speed = gui.slider_float("Jet Exhaust Speed", jet_speed, 0.1, 2.0)
        
        gui.text("")
        gui.text("Rendering & Visual Layers:")
        
        enable_ray_tracer = gui.checkbox("Enable Relativistic Ray Tracer", enable_ray_tracer)
        enable_particles = gui.checkbox("Enable Accretion Particles", enable_particles)
        show_jets = gui.checkbox("Render Relativistic Jets", show_jets)
        show_grid = gui.checkbox("Show Lensed Coordinate Grid", show_grid)
        hawking_enabled = gui.checkbox("Hawking Radiation Glow", hawking_enabled)
        
        res_scale_idx = gui.slider_int("Ray Tracer Quality (0-3)", res_scale_idx, 0, 3)
        gui.text(f"  Current Resolution: {res_scales[res_scale_idx]:.2f}x")
        
        gui.text("")
        gui.text("Observer Viewpoint Mode:")
        cam_mode_idx = gui.slider_int("Camera Mode (0-3)", cam_mode_idx, 0, 3)
        gui.text(f"  Mode: {cam_modes[cam_mode_idx]}")
        gui.text(f"  Camera Radius r: {cam_r:.2f}")
        
        gui.end()
        window.show()
if __name__ == '__main__':
    main()
