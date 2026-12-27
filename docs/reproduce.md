# Reproduce the bundled studies

Run from the project directory after installation. Use fresh output folders. Data downloads default to data/. Set NEURORETAIN_DATA to use another cache. The bundled examples/ and pilot/ directories are read-ready reference runs. These commands write separate copies.

```sh
python -m neuroretain prepare configs/mnist.yaml
python -m neuroretain train configs/mnist.yaml --set algorithm=finetune --name mnist-finetune
python -m neuroretain train configs/mnist.yaml --set algorithm=er --name mnist-er
python -m neuroretain train configs/mnist.yaml --name mnist-afamr --stop-after 2
python -m neuroretain resume runs/mnist-afamr/checkpoint.pt
python -m neuroretain compare runs/mnist-finetune runs/mnist-er runs/mnist-afamr --out comparison
python -m neuroretain sweep configs/pilot.yaml --root replicated
python -m neuroretain sweep configs/smoke_ablation.yaml --root replicated
python -m neuroretain sweep configs/smoke_methods.yaml --root replicated
python -m neuroretain prepare configs/cifar10.yaml
python -m neuroretain sweep configs/smoke_cifar10.yaml --root replicated
python -m neuroretain prepare configs/cifar100.yaml
python -m neuroretain sweep configs/smoke_cifar100.yaml --root replicated
```

The smoke ablation grid reuses the full condition from the pilot. Repeating a grid skips completed IDs and resumes interrupted IDs with a committed checkpoint. The latest checkpoint represents a completed task. Mid-task work is repeated. For a crash before the first commit choose a fresh root. Keep the dataset, package versions and machine fixed on resume. Check matrix_005.json, memory counts and losses against the original run. Runtime and memory allocator readings may vary. Uninterrupted and resumed training are compared in tests/test_engine.py.

For the larger research design inspect the grid first. Remove --dry-run to execute. These grids can require substantial time and disk space.

```sh
python -m neuroretain sweep configs/capacity.yaml --dry-run
python -m neuroretain sweep configs/bytes.yaml --dry-run
python -m neuroretain sweep configs/noise.yaml --dry-run
python -m neuroretain sweep configs/ablations.yaml --dry-run
python -m neuroretain sweep configs/protocols.yaml --dry-run
python -m neuroretain train configs/mnist_full.yaml
python -m neuroretain train configs/fashion_mnist.yaml
python -m neuroretain train configs/cifar10.yaml
python -m neuroretain train configs/cifar100.yaml
python -m neuroretain train configs/tiny_imagenet.yaml
python -m neuroretain plot examples/mnist-afamr
```

The original Windows CPU runs used Python 3.12.7, torch 2.8.0+cpu, torchvision 0.23.0+cpu, NumPy 2.4.2, pandas 3.0.1, SciPy 1.18.0, scikit-learn 1.9.0, Matplotlib 3.11.1 and seaborn 0.13.2. Preserve metadata.json, config.json, events.jsonl, history.json and checkpoint.pt. Never train on stored evaluation embeddings. Each task matrix is lower triangular. Run IDs in a sweep derive from the configuration. Keep separate catalogs for different hardware or code revisions.
