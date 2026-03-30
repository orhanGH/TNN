import numpy as np

class MultiSOM:
    def __init__(self,
                 grid_shape,        
                 n_features,        
                 n_maps=2,         
                 sigma=1.0,        
                 eta0=0.5,         
                 eta_end=0.01,     
                 t_max=10000,       
                 init_mode="unit", 
                 X=None,           
                 rng=None):

        # constraints from assignment 
        g = len(grid_shape)
        assert 1 <= g <= 5, "grid dimension g must satisfy g <= 5"
        assert n_features < 7, "input dimension N must be < 7"

        self.grid_shape = tuple(grid_shape)
        self.g = g
        self.K = int(np.prod(grid_shape)) 
        self.N = n_features
        self.M = n_maps
        self.sigma = float(sigma)         
        self.eta0 = float(eta0)
        self.eta_end = float(eta_end)
        self.t_max = int(t_max)
        self.rng = np.random.default_rng(rng)

        # neuron coordinates in the grid G  
        self.coords = np.indices(self.grid_shape).reshape(self.g, -1).T
        # shape: (K, g)
        diff = self.coords[:, None, :] - self.coords[None, :, :]  # (K, K, g)
        self.grid_dist2 = np.sum(diff ** 2, axis=2)     

        # initialize centers C_j 
        if init_mode == "unit":
            # random in unit cube
            self.C = self.rng.random((self.M, self.K, self.N))
        elif init_mode == "data":
            assert X is not None, "Need training data X for init_mode='data'"
            X = np.asarray(X)
            assert X.shape[1] == self.N
            idx = self.rng.integers(0, X.shape[0], size=self.K)
            centers = X[idx]                       
            # same initial centers for all partner maps 
            self.C = np.repeat(centers[None, :, :], self.M, axis=0)

    # Gaussian neighborhood h(dist(i,j), t) with fixed sigma (size s)
    def neighborhood(self, i, j):
        diff = self.coords[i] - self.coords[j]
        dist2 = np.dot(diff, diff)
        return np.exp(-dist2 / (2.0 * self.sigma ** 2))

    # exponentially decaying learning rate
    def eta(self, t):
        return self.eta0 * (self.eta_end / self.eta0) ** (t / self.t_max)
    
    def train(self, X, n_epochs=10):
        X = np.asarray(X)
        P = len(X)
        self.t_max = n_epochs * P * self.M  
        t = 0
        for epoch in range(n_epochs):
            perm = self.rng.permutation(P)
            for p in perm:
                x = X[p]
                for m in range(self.M):
                    # BMU
                    diff = self.C[m] - x
                    dist2 = np.sum(diff**2, axis=1)
                    j = np.argmin(dist2)
                    # Neighborhood
                    h = np.exp(-self.grid_dist2[j] / (2 * self.sigma ** 2))
                    # Learning rate
                    lr = self.eta(t)
                    # Update
                    self.C[m] += lr * h[:, None] * (x - self.C[m])
                    t += 1

    def save_centers(self, filename, map_index=0):
        centers = self.C[map_index]
        with open(filename, "w") as f:
            for c in centers:
                f.write(" ".join(f"{v:.6f}" for v in c) + "\n")