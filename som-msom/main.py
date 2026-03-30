import numpy as np
from m_som import MultiSOM
from plot import plot_som, plot_all_maps
from matplotlib import pyplot as plt

# Uniform circle sampling
def sample_circle(center, radius, n, rng=None):
    rng = np.random.default_rng(rng)
    theta = rng.uniform(0, 2*np.pi, size=n)
    r = radius * np.sqrt(rng.uniform(0, 1, size=n))
    x = center[0] + r * np.cos(theta)
    y = center[1] + r * np.sin(theta)
    return np.stack([x, y], axis=1)

# three circular areas
def generate_three_areas(n_per_area=500, seed=42):
    rng = np.random.default_rng(seed)
    A1 = sample_circle((0.25, 0.25), 0.15, n_per_area, rng)
    A2 = sample_circle((0.75, 0.25), 0.15, n_per_area, rng)
    A3 = sample_circle((0.50, 0.75), 0.15, n_per_area, rng)
    return np.vstack([A1, A2, A3])

def main():
    # 1) Training data
    X = generate_three_areas()

    # 2) Parameters 
    som = MultiSOM(
        grid_shape=(10, 10),  # g = 2, K = 100
        n_features=2,         # N = 2
        n_maps=4,             # M = 4
        sigma=1.5,            # Neighborhood size
        eta0=0.5,
        eta_end=0.01,
        init_mode="data",
        X=X,
        rng=123
    )

    # 3) Training
    som.train(X, n_epochs=20)

    plot_all_maps(X, som)
    # 4) Write centers of first map to file
    som.save_centers("PA-D_net.txt", map_index=0)

if __name__ == "__main__":
    main()
