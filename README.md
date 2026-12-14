# TNN — Neural Network Models

This repository collects small neural-network implementations and experiments, including feed-forward networks, a radial-basis-function network, and a multi-map self-organizing map.

## Projects

- **`encoder/`** — a feed-forward encoder implemented with Python’s standard library, with 8-bit encoder datasets.
- **`mlp/`** — a feed-forward multilayer perceptron implemented with Python’s standard library and PA-A training datasets.
- **`rbf/`** — an RBF network implemented with PyTorch; trains on the included PA-A datasets and writes learning-curve results.
- **`som-msom/`** — a multi-map SOM experiment that generates three synthetic point clusters, trains a map, and saves map centers.

Each project has its own `main.py` and should be treated as a separate experiment. Run commands from that project’s directory so its relative dataset paths resolve. For example, the encoder expects its data beneath `encoder/encoder_datasets_8bit/`:

```bash
cd encoder
mkdir -p results
python main.py
```

The encoder and MLP scripts write learning curves under `results/`; create that directory before running them. The RBF experiment requires PyTorch and Matplotlib and creates its results directory itself:

```bash
cd rbf
python main.py
```

## Notes

- `encoder/` and `mlp/` use plain Python; `rbf/` and `som-msom/` use numerical/plotting libraries.
- The MLP script currently contains Windows-style dataset paths; adjust them for your operating system if they do not resolve.
- `som-msom/main.py` imports plotting helpers from `plot.py`, which is not present in the current repository tree. Supply that module before running the SOM entry point.
- There is no shared dependency manifest; install dependencies for the individual experiment you intend to run.

## About me

Hi, I'm **Orhan Ugur** ([@orhanGH](https://github.com/orhanGH)). This repository is part of my work in machine learning, physics, data processing, and software development.
