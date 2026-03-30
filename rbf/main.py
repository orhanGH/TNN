import torch 
import random 
import re
import os

import matplotlib.pyplot as plt

# random seed
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)

# radial basis function - gaussian
def rb_function(x,c,s):
    return torch.exp(- ((x - c) ** 2) / (2 * s ** 2))

# init rbf
def init_rbn(layer_size, n_out, max_weight=0.5, min_weight=-0.5, low=0.1, high=2.0):
    # setting centers for multi-dimensional data
    low = torch.tensor(low,dtype=torch.float32)
    high = torch.tensor(high,dtype=torch.float32)
    
    # setting weights for the layer between rbf and output
    weights = []
    for _ in range(layer_size):
        rbf_weights = []
        for _ in range(n_out):
            weight = random.uniform(min_weight, max_weight)
            rbf_weights.append(weight)
        weights.append(rbf_weights) 
    # setting centers and spreads
    centers = (high - low) * torch.rand(layer_size) + low # uniform distribution, uninformed setting

    dists = torch.cdist(centers.unsqueeze(1), centers.unsqueeze(1))  # (K, K), pairwise distances of each center
    nearest = dists + torch.eye(len(centers)) * 1e9 
    avg_nn = nearest.min(dim=1).values.mean() # mean distance to nearest neighbor for each center
    size = torch.full((len(centers),), avg_nn)
    
    return torch.tensor(weights,dtype=torch.float32), centers, size

# helper function - parsing the inputs and outputs from header
def parse_header_n_m(path):
    with open(path, "r", encoding="utf-8") as f:
        header_blob = []
        for line in f:
            s = line.strip()
            # skipping irrelevant lines
            if s.startswith("#"):
                header_blob.append(s)
            else:
                # stopping once we hit the first data line
                break
    header_text = " ".join(header_blob)
    mN = re.search(r"\bN\s*=\s*(\d+)\b", header_text)
    mM = re.search(r"\bM\s*=\s*(\d+)\b", header_text)
    if not (mN and mM):
        raise ValueError(f"Could not parse in {path}. Header seen: {header_text!r}")
    return int(mN.group(1)), int(mM.group(1))

# preparing the dataset for training/evaluation 
def load_data(path, n_inputs, n_outputs):
    X, Y = [], [] 
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if (not s) or s.startswith("#"): 
                continue
            parts = [float(v) for v in s.split()]
            x = parts[:n_inputs]
            y = parts[n_inputs:n_inputs+n_outputs]
            X.append(x); Y.append(y)
    return X, Y

# gradient descent weight update
def grad_desc(weights, learning_rate, phi, t, y_pred):
    # error vector (M,)
    error = y_pred - t  # (M,)

    # gradient: (K, 1) @ (1, M) -> (K, M)
    grad_W = phi.unsqueeze(1) @ error.unsqueeze(0)

    # gradient step
    return weights - learning_rate * grad_W

# forward pass 
def forward(x, weights, centers, sizes):
    # converting input to tensor
    x = torch.tensor(x, dtype=torch.float32)

    # RBF activations φ_k(x)
    rbf_activations = []
    for i in range(len(centers)):
        act = rb_function(x, centers[i], sizes[i])  # scalar tensor
        rbf_activations.append(act)
    phi = torch.stack(rbf_activations)  # (K,)

    # output layer: y = φ^T W
    # weights: (K, M)
    y = phi @ weights  # (M,)
    
    return y, phi

def plot_learning_curves(results_dir="results", dataset_ids=None):
    if dataset_ids is None:
        dataset_ids = ["01","02","03","04","05","06"]

    plt.figure()
    for ds in dataset_ids:
        curve_path = os.path.join(results_dir, f"learning_curve_ds{ds}.txt")
        if not os.path.exists(curve_path):
            print(f"[plot] Warning: {curve_path} not found, skipping.")
            continue

        epochs = []
        losses = []

        with open(curve_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) != 2:
                    continue
                e, sse = int(parts[0]), float(parts[1])
                epochs.append(e)
                losses.append(sse)

        if epochs:
            plt.plot(epochs, losses, label=f"ds{ds}")

    plt.xlabel("Epoch")
    plt.ylabel("Sum of Squared Errors (SSE)")
    plt.title("RBF Training Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def run_all():
    dataset_ids = ["01","02","03","04","05","06"]

    # make sure results directory exists
    os.makedirs("results", exist_ok=True)

    for ds in dataset_ids:
        # File paths
        train_path = os.path.join("training_data",  f"PA-A_training_data_{ds}.txt")
        test_path  = os.path.join("evaluating_data",     f"PA-A_test_data_{ds}.txt")
        
        # parse header
        n_inputs, n_outputs = parse_header_n_m(train_path)

        # hyperparameters
        num_rbf = 10
        lr = 0.01
        num_epochs = 500

        # init network
        weights, centers, sizes = init_rbn(num_rbf, n_outputs)

        # load data
        train_x, train_y = load_data(train_path, n_inputs, n_outputs)
        test_x,  test_y  = load_data(test_path,  n_inputs, n_outputs)

        # separating curve file per dataset
        curve_path = os.path.join("results", f"learning_curve_ds{ds}.txt")

        # init curve file
        with open(curve_path, "w") as f:
            f.write("#epoch sse\n")

        # training
        for epoch in range(num_epochs):
            epoch_loss = 0.0

            for x, t in zip(train_x, train_y):
                x_in = x[0] if isinstance(x, (list, tuple)) else x
                t_tensor = torch.tensor(t, dtype=torch.float32)

                y_pred, phi = forward(x_in, weights, centers, sizes)

                diff = t_tensor - y_pred
                sse = 0.5 * torch.sum(diff * diff).item()
                epoch_loss += sse

                weights = grad_desc(weights, lr, phi, t_tensor, y_pred)

            # log once per epoch
            with open(curve_path, "a") as f:
                f.write(f"{epoch} {epoch_loss}\n")

        # evaluation
        total_sse = 0.0
        for x, t in zip(test_x, test_y):
            x_in = x[0] if isinstance(x, (list, tuple)) else x
            t_tensor = torch.tensor(t, dtype=torch.float32)

            y_pred, _ = forward(x_in, weights, centers, sizes)
            diff = t_tensor - y_pred
            total_sse += 0.5 * torch.sum(diff * diff).item()

        print(f"Dataset {ds}: Test SSE = {total_sse:.4f}")

if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    run_all()
    plot_learning_curves()