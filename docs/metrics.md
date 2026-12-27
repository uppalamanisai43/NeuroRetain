# Reading the results

## Evaluation protocol

After learning task $t$, the evaluator runs every test split $j$ from 1 through $t$.
Every example competes against all observed classes. The evaluator uses the split
index only to accumulate counts. The model receives images and has a single active
classifier. It runs in evaluation mode with gradients disabled.

Each run records a ragged lower triangle in `matrix_001.json`, `matrix_002.json`,
and subsequent task files. Element $A_{t,j}$ is the fraction of correct predictions
on test task $j$ after training through task $t$. Upper-triangle cells have no
observations and are left blank in the heatmap. The latest row appears as
`scores` in each task record in `history.json`.

| Field | Definition at step $t$ |
|---|---|
| `accuracy` | Mean of $A_{t,j}$ over $j=1,\dots,t$, giving each task equal weight. The last row gives final average accuracy. |
| `current_accuracy` | Diagonal element $A_{t,t}$. |
| `forgetting` | Mean of $\max_{j\le k<t}A_{k,j}-A_{t,j}$ over previous tasks $j<t$. Negative values indicate improvement beyond earlier peaks. |
| `bwt` | Backward transfer, the mean of $A_{t,j}-A_{j,j}$ over $j<t$. Positive values indicate gains relative to initial learning. |
| `confusion` | Counts across all evaluated images. Rows are true class indices and columns are predicted indices. The figure divides each row by its support. |
| `class_accuracy` | Correct predictions divided by test support for each class. |
| `macro_f1` | Unweighted mean of class F1 scores with zero assigned to undefined ratios. |

For the first task, forgetting and backward transfer are set to zero by convention.
Values in JSON and CSV are fractions. A change of 0.01 means one percentage point.
Class indices start at zero and follow arrival order. Read
`metadata["classes"][metadata["order"][i]]` from `metadata.json` to recover the
dataset label at classifier index `i`.

## Timing and storage

* `latency_ms` divides the observed batched forward time in milliseconds by the
  number of evaluated images. It includes the encoder and classifier, including
  the first measured batch, and excludes data loading, transfer, transforms,
  argmax and metric computation. CUDA is synchronized at timing boundaries.
  For a latency study, match the evaluation batch size, device and runtime.
* `train_seconds` covers a training stage including task setup, optimization
  and memory updates. Evaluation and checkpoint writes are outside the timer.
* `replay_seconds` measures explicitly timed replay work including sampling,
  replay forward computations and buffer updates. Shared backward passes and
  optimizer steps also do work for replay. For total incremental cost, compare
  elapsed training times under a matched setup.
* `memory.bytes` measures the stored replay tensors. The per-category breakdown
  and retained item count appear beside it. `total_bytes` includes extra algorithm
  state such as teacher copies. Model and optimizer tensor storage are recorded
  separately. Tensor counts exclude Python object overhead, temporary workspaces,
  dataset caches, filesystem artifacts and the allocator's unused pool.
* `gpu_peak_bytes` is PyTorch's maximum allocated CUDA memory during the stage
  including evaluation. CPU runs record zero. Inspect the full history to
  identify transient peaks.

## Rebuild figures and compare completed runs

Run these commands from the project root using the bundled MNIST examples.

```sh
python -m neuroretain plot examples/mnist-afamr
python -m neuroretain compare examples/mnist-finetune examples/mnist-er examples/mnist-afamr --out comparison/mnist
```

Each run's `figures/` contains 300 dpi PNG files and SVG files with editable text.
The loss chart uses mean epoch objectives, with dashed lines at task boundaries.
Loss scales can vary across algorithms. The PCA chart uses a uniform sample of
up to `embedding_limit` test embeddings, with a separate random generator.
PCA is fitted solely for visualization. The learner never reads these embeddings.
The PCA chart is omitted if the features are constant or fewer than two dimensions
or examples are available. A memory distribution requires stored examples, and a
priority histogram requires stored priorities.

The comparison command writes the following files into its output directory.
Use a separate output directory for each study.

* `raw.csv` contains one row per run, final scores, final storage, peak GPU
  allocation across stages and summed training and replay times.
* `summary.csv` groups runs by protocol, algorithm, training noise, memory limits
  and ablation. The protocol key identifies shared settings such as dataset,
  model, task count, split sizes, class-order policy, learning rate and epochs.
  Repeats with the same seed in one condition are averaged before computing
  across-seed statistics. For each metric the suffixes `_n`, `_mean`, `_sd`,
  `_low` and `_high` indicate seed count, mean, sample standard deviation and
  the endpoints of a two-sided 95% Student t interval. The half-width is
  $t_{0.975,n-1}s/\sqrt{n}$. SD and interval endpoints are blank for one seed.
  The interval assumes independent seed-level estimates and is left unclipped.
  Use enough seeds and report the seed count. A single run is descriptive only.
* `noise_drop` in the summary measures clean-training accuracy minus noisy-training
  accuracy for the **same seed** and all other settings held fixed. Both conditions
  use clean test labels. A positive value indicates degradation. Without a matching
  clean control the paired estimate is absent.
* `figures.json` lists the comparison figures produced in this invocation and
  the runs that contributed. Each panel uses the intersection of available seeds
  across the observed conditions in that panel. A panel can therefore use fewer
  seeds than the corresponding rows of the summary. Error bars represent 95%
  intervals for condition means when at least two seeds are available.

Algorithm and time comparisons require multiple algorithms. The memory curve
uses measured final extra storage in KiB and requires variation in measured
storage. Noise and ablation comparisons require multiple levels of their
respective variable. A grid with no common seeds has no matched panel. Keep
hyperparameters fixed when interpreting a controlled comparison. Varying the
seed also varies class order unless `order_seed` or `class_order` is fixed.
