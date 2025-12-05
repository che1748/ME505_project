import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.special import j0, j1
from scipy.optimize import root_scalar
from matplotlib import cm

def hot_drink_cooling_animation():
    # Physical parameters for hot drink
    r_i = 0.04          # Cup radius (m) - typical mug
    T_initial = 90      # Initial hot drink temperature (°C)
    T_ambient = 25      # Ambient temperature (°C)
    alpha = 1.4e-7      # Thermal diffusivity of water (m²/s)
    h = 15              # Convective heat transfer coefficient (W/m²K)
    k = 0.6             # Thermal conductivity of liquid (W/mK)
    

    
    # Spatial grid
    r_points = 200
    theta_points = 200
    r = np.linspace(0, r_i, r_points)
    theta = np.linspace(0, 2*np.pi, theta_points)
    
    # Create 2D grid for cylindrical coordinates
    R, Theta = np.meshgrid(r, theta)
    
    # Convert to Cartesian coordinates for 3D plotting
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)
    
    # Find eigenvalues from transcendental equation
    def transcendental_eq(lam):
        return lam * j1(lam * r_i) - (h/k) * j0(lam * r_i)
    
    # Find first n roots
    n_terms = 10
    lambda_n = np.zeros(n_terms)
    
    for n in range(n_terms):
        guess = (n + 0.25) * np.pi / r_i
        sol = root_scalar(transcendental_eq, x0=guess, x1=guess+0.1)
        if sol.converged:
            lambda_n[n] = sol.root
        else:
            print(f'Solution for n={n} did not converge')

    print(lambda_n)
    
    # Calculate coefficients a_n
    a_n = np.zeros(n_terms)
    
    def T_initial_profile(r):
        return T_initial * np.ones_like(r)  # Uniform initial temperature
    
    for n in range(n_terms):
        R_n = j0(lambda_n[n] * r)
        norm_sq = np.trapezoid(R_n**2 * r, r)
        numerator = np.trapezoid((T_initial_profile(r) - T_ambient) * R_n * r, r)
        a_n[n] = numerator / norm_sq
    

    # Temperature solution function for any position and time
    def temperature_field(r, t):
        """Return temperature at radial position r and time t"""
        if t == 0:
            return T_initial_profile(r)
        
        result = T_ambient * np.ones_like(r)
        for n in range(n_terms):
            result += a_n[n] * j0(lambda_n[n] * r) * np.exp(-alpha * lambda_n[n]**2 * t)
        return result 
    
    # Create figure for 3D plot
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Calculate initial temperature field
    T_initial_2D = temperature_field(R.ravel(), 0).reshape(R.shape)
    
    surf = ax.plot_surface(X, Y, T_initial_2D,
                         vmin=T_ambient, vmax=T_initial)
    
    
    
    # Set aspect ratio and labels
    #ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_xlim(-r_i*1.1, r_i*1.1)
    ax.set_ylim(-r_i*1.1, r_i*1.1)
    ax.set_zlim(T_ambient, T_initial)
    
    # Add colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.8, aspect=20, pad=0.05)
    cbar.set_label('Temperature (°C)', fontsize=12)
    
    time_text = ax.text2D(0.05, 0.95, 'Time: 0.0 min', transform=ax.transAxes, fontsize=12,
                         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Time parameters for animation
    total_time = 3600
    n_frames = 60
    time_points = np.linspace(0, total_time, n_frames)


    def update(frame):
        ax.clear()
        t = time_points[frame]
        T_2D = temperature_field(R.ravel(), t).reshape(R.shape)

        surf = ax.plot_surface(X, Y, T_2D,   
                         vmin=T_ambient, vmax=T_initial,
                         linewidth=0, antialiased=True)
        
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_xlim(-r_i*1.1, r_i*1.1)
        ax.set_ylim(-r_i*1.1, r_i*1.1)
        ax.set_zlim(T_ambient, T_initial)

        t = time_points[frame]
        minutes = t / 60
        time_text = ax.text2D(0.05, 0.95, f'Time: {minutes:.1f} min', 
                            transform=ax.transAxes, fontsize=12,
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
    

        return surf,
        
    ani = FuncAnimation(fig, update, frames=n_frames, interval=100, repeat=True)

    plt.tight_layout()
    plt.show()

    return ani
    

# Run the animation
if __name__ == "__main__":
    hot_drink_cooling_animation()