import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.special import j0, j1
from scipy.optimize import root_scalar

def hot_drink_cooling_animation():
    # Physical parameters for hot drink
    r_i = 0.035           # Typical mug radius (3.5 cm in meters)
    T_initial = 90        # Initial hot drink temperature (°C) - hot but not boiling
    T_ambient = 25        # Ambient temperature (°C)
    alpha = 1.43e-7       # Thermal diffusivity of water at ~90°C (m²/s)
    h = 12                # Convective heat transfer coefficient for still air (W/m²K)
    k = 0.67              # Thermal conductivity of water (W/mK)
    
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
    
    # Equation (14): h * J0(λ * r_i) - k * λ * J1(λ * r_i) = 0
    def transcendental_eq(lam):
        return h * j0(lam * r_i) - k * lam * j1(lam * r_i)
    
    # Find first n roots
    n_terms = 15  # Increased for better accuracy
    lambda_n = np.zeros(n_terms)
    
    # Find roots systematically
    for n in range(n_terms):
        # Better initial guess based on asymptotic behavior
        guess = (n + 0.25) * np.pi / r_i
        # Search in a reasonable range
        bracket = [guess, guess + np.pi / r_i]
        
        try:
            sol = root_scalar(transcendental_eq, bracket=bracket)
            if sol.converged:
                lambda_n[n] = sol.root
            else:
                # Try alternative method
                sol = root_scalar(transcendental_eq, x0=guess, x1=guess+0.1)
                lambda_n[n] = sol.root
        except:
            # Use asymptotic approximation for large n
            lambda_n[n] = (n + 0.25) * np.pi / r_i
    

    def initial_profile(r):
        return T_initial * np.ones_like(r)  # Uniform initial temperature
    
    a_n = np.zeros(n_terms)
    
    for n in range(n_terms):
        lam = lambda_n[n]
        
        # Numerator: ∫₀^{r_i} r * (T_i - T_a) * J₀(λ_n r) dr
        # With uniform initial temperature, this simplifies
        integrand_num = (T_initial - T_ambient) * j0(lam * r) * r
        numerator = np.trapezoid(integrand_num, r)
        
        # Denominator: ∫₀^{r_i} r * [J₀(λ_n r)]² dr
        # Using known formula for Bessel function orthogonality
        J0_term = j0(lam * r_i)
        J1_term = j1(lam * r_i)
        denominator = (r_i**2 / 2) * (J0_term**2 + J1_term**2)
        
        # Alternative: numerical integration for verification
        # integrand_den = (j0(lam * r)**2) * r
        # denominator = np.trapz(integrand_den, r)
        
        a_n[n] = numerator / denominator
    

    # Temperature solution function
    def temperature_field(r, t):
        """Return temperature at radial position r and time t"""
        if t == 0:
            return initial_profile(r)
        
        result = T_ambient * np.ones_like(r)
        for n in range(n_terms):
            # Only include significant terms
            if abs(a_n[n]) > 1e-3:
                decay = np.exp(-alpha * lambda_n[n]**2 * t)
                result += a_n[n] * j0(lambda_n[n] * r) * decay
        
        return result
    
    temperature_field_vec = np.vectorize(temperature_field)

    tt = np.linspace(0.1,120,500)
    plt.plot(tt, temperature_field_vec(0,tt*60))
    plt.xlabel('time (min)')
    plt.ylabel('Temperature (℃)')
    plt.savefig('T_t_profile.pdf')


    # Create figure for 3D plot

    # First get the snapshot when the overall temperature is about 70 C.
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    T_2D = temperature_field(R.ravel(), 4200).reshape(R.shape)
    
    surf = ax.plot_surface(X, Y, T_2D, cmap='hot_r',
                         vmin=T_ambient, vmax=T_initial,
                         linewidth=0, antialiased=True, alpha=0.9)
    
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_xlim(-r_i*1.1, r_i*1.1)
    ax.set_ylim(-r_i*1.1, r_i*1.1)
    ax.set_zlim(T_ambient, T_initial)
    ax.set_zlabel('Temperature (°C)', fontsize=12)
    time_text = ax.text2D(0.05, 0.95, 'Time: 70.0 min', transform=ax.transAxes, 
                         fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.view_init(elev=np.pi/2, azim=0)
    #colorbar
    cbar = fig.colorbar(surf, ax=ax, shrink=0.6, aspect=20, pad=0.1)
    cbar.set_label('Temperature (°C)', fontsize=12)
    plt.savefig('t=70min.pdf')



    ax.clear()

    # Set up the plot
    T_initial_2D = temperature_field(R.ravel(), 0).reshape(R.shape)
    
    surf = ax.plot_surface(X, Y, T_initial_2D, cmap='hot_r',
                         vmin=T_ambient, vmax=T_initial,
                         linewidth=0, antialiased=True, alpha=0.9)
    
    # Labels and limits
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_xlim(-r_i*1.1, r_i*1.1)
    ax.set_ylim(-r_i*1.1, r_i*1.1)
    ax.set_zlim(T_ambient, T_initial)
    ax.set_zlabel('Temperature (°C)', fontsize=12)
    ax.set_title('Cooling of Hot Drink in Cylindrical Cup', fontsize=14, pad=20)
    

    
    # Time text
    time_text = ax.text2D(0.05, 0.95, 'Time: 0.0 min', transform=ax.transAxes, 
                         fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Time parameters
    total_time = 10800  
    n_frames = 60
    time_points = np.linspace(0, total_time, n_frames)
    
    def update(frame):
        ax.clear()
        t = time_points[frame]
        T_2D = temperature_field(R.ravel(), t).reshape(R.shape)
        
        surf = ax.plot_surface(X, Y, T_2D, cmap='hot_r',
                             vmin=T_ambient, vmax=T_initial,
                             linewidth=0, antialiased=True, alpha=0.9)
        
        # Set labels and limits
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.set_zlabel('Temperature (°C)', fontsize=12)
        ax.set_xlim(-r_i*1.1, r_i*1.1)
        ax.set_ylim(-r_i*1.1, r_i*1.1)
        ax.set_zlim(T_ambient, T_initial)
        
        # Update time text
        minutes = t / 60
        time_str = f'Time: {minutes:.1f} min'
        ax.text2D(0.05, 0.95, time_str, transform=ax.transAxes, 
                 fontsize=12, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_title(f'Cooling of Hot Drink - {minutes:.1f} min', fontsize=14, pad=20)
        
        return surf,
    
    # Create animation
    ani = FuncAnimation(fig, update, frames=n_frames, interval=100, repeat=True, blit=False)

    plt.tight_layout()
    plt.show()
    
    return ani

# Run the animation
if __name__ == "__main__":
    ani = hot_drink_cooling_animation()

    
    # Save the animation
    ani.save('hot_drink_cooling.gif', writer='pillow', fps=10)