import random, math, re

# setting random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# defining activation functions and their derivatives
def act_logistic(x): return 1.0 / (1.0 + math.exp(-x))
def act_tanh(x):     return math.tanh(x)
def act_identity(x): return x

def d_logistic(y):   return y * (1.0 - y)
def d_tanh(y):       return 1.0 - y * y
def d_identity(y):   return 1.0

ACT = {"logistic": act_logistic, "tanh": act_tanh, "identity": act_identity}
DACT = {"logistic": d_logistic, "tanh": d_tanh, "identity": d_identity}

# initializing MLP weights - step 1
def init_mlp(layer_sizes, min_weight=-2.0, max_weight=2.0):
    weights = []
    # creating weight matrices for each layer
    for l in range(len(layer_sizes) - 1):
        n_in  = layer_sizes[l]
        n_out = layer_sizes[l+1]
        layer_w = []
        for i in range(n_out):
            row = [random.uniform(min_weight, max_weight) for _ in range(n_in + 1)]  # +1 bias
            layer_w.append(row)
        weights.append(layer_w)
    # we get a list of weight matrices
    # for [3,5,2] MLP we get two matrices: 5x4 and 2x6
    return weights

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

# preparing the dataset for training/evaluation - step 2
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

# forward pass through the MLP - function for step 3
def forward(x, weights, activations):
    layer_as = [x]
    layer_zs = [None]
    a = x
    for l in range(len(weights)):
        W = weights[l]
        a_with_bias = a + [1.0]
        act_fn = ACT[activations[l]]
        next_a, zs = [], []
        for i in range(len(W)):
            s = 0.0
            row = W[i]
            for j in range(len(row)):
                s += row[j] * a_with_bias[j]
            zs.append(s)
            next_a.append(act_fn(s))
        layer_zs.append(zs)
        layer_as.append(next_a)
        a = next_a
    return layer_as, layer_zs

# backpropagation algorithm - function for steps 4, 5 and 6
def backprop(x, t, weights, activations, etas):
    layer_as, layer_zs = forward(x, weights, activations) # step 3
    deltas = [None] * len(layer_as)
    L = len(layer_as) - 1
    y = layer_as[L]

    # output delta
    dout = DACT[activations[-1]]
    delta_L = [(y[k] - t[k]) * dout(y[k]) for k in range(len(y))] # step 4
    deltas[L] = delta_L

    # deltas of the hidden layers
    for l in range(L-1, 0, -1):
        dact = DACT[activations[l-1]]
        a_l = layer_as[l]
        W_next = weights[l]
        delta_next = deltas[l+1]
        d_l = []
        for j in range(len(a_l)):
            s = 0.0
            for i in range(len(W_next)):
                s += delta_next[i] * W_next[i][j]  # skipping bias column 
            d_l.append(dact(a_l[j]) * s)
        deltas[l] = d_l

    # updating weights
    for l in range(len(weights)):
        eta = etas[l]
        a_l = layer_as[l] + [1.0]
        delta_next = deltas[l+1]
        W = weights[l]
        for i in range(len(W)):
            for j in range(len(W[i])):
                grad = delta_next[i] * a_l[j]
                W[i][j] -= eta * grad # step 6

# helper function - computing sum of squared errors 
def compute_sse(X, Y, weights, activations):
    sse = 0.0
    for x, t in zip(X, Y):
        a, _ = forward(x, weights, activations)
        y = a[-1]
        for k in range(len(t)):
            diff = t[k] - y[k]
            sse += 0.5 * diff * diff
    return sse

# training function over the dataset
def train_set(train_x, train_y, weights, activations, etas, epochs, curve_path):
    with open(curve_path, "w") as f:
        for ep in range(epochs):
            for x, t in zip(train_x, train_y):
                backprop(x, t, weights, activations, etas)
            err = compute_sse(train_x, train_y, weights, activations)
            f.write(f"{ep} {err}\n")

# using sum of squared errors for evaluation
def evaluate_set(test_x, test_y, weights, activations):
    return compute_sse(test_x, test_y, weights, activations)

# helper function - different activations for per-dataset 
def output_activation_for(ds_id):
    # logistic for first 4 datasets, tanh for last 2
    return "logistic" if ds_id in {"05", "06"} else "tanh"

# helper function - setting the learning rates per dataset
def learning_rates_for(ds_id, n_layers):
    if ds_id in {"05", "06"}:
        base = 0.05
    else:
        base = 0.03
    return [base] * n_layers # increasing per layer 

# training and evaluating over all datasets
def run_all():
    dataset_ids = ["01","02","03","04","05","06"]
    for ds in dataset_ids:
        # File paths were assumed such that, they exist in these directories
        train_path = f"training_data\PA-A_training_data_{ds}.txt"
        test_path  = f"test\test_all_256.txt"

        # Saving the number of inputs and outputs after parsing header
        n_inputs, n_outputs = parse_header_n_m(train_path)

        # Building a 1-hidden-layer MLP -> [N, H, M]
        H = 5   # hidden layer size
        layer_sizes = [n_inputs, H, n_outputs]

        # Activations: tanh hidden, tanh/logistic output depending on dataset
        out_act = output_activation_for(ds)
        activations = ["tanh", out_act]

        # Initializing weights and learning rates
        weights = init_mlp(layer_sizes)
        etas = learning_rates_for(ds, n_layers=len(layer_sizes)-1)

        # Loading data
        train_x, train_y = load_data(train_path, n_inputs, n_outputs)
        test_x,  test_y  = load_data(test_path,  n_inputs, n_outputs)

        # Training
        curve_path = f"results/learning_curve_{ds}.txt"
        train_set(train_x, train_y, weights, activations, etas, epochs=300, curve_path=curve_path)

        # Evaluating
        test_err = evaluate_set(test_x, test_y, weights, activations)
        print(f"[{ds}] test SSE = {test_err:.6f} -> curve in {curve_path}")

if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    run_all()
