# Configuration

The flat YAML schema and defaults live in [config.py](../neuroretain/config.py). Every run saves resolved settings as config.json. Repeat --set KEY=VALUE to override individual fields using YAML syntax. Unknown keys fail. A sweep names a base YAML relative to itself, optional fixed overrides and a grid of lists. Every Cartesian combination is run.

| Settings | Meaning |
|---|---|
| dataset, data_dir, download | Source and local cache. See datasets.md. |
| seed, order_seed, class_order, tasks | RNG seed, optional independent order seed, explicit original-ID permutation and number of increments |
| val_fraction, train_per_class, test_per_class | Validation fraction and optional per-class caps after splitting. null includes all eligible images. |
| noise, augment, crop_padding, flip_probability | Fraction of wrong training labels, augmentation switch, translation margin and RGB flip probability |
| model, hidden | mlp, cnn, resnet18, resnet34 or mobilenet_v3. Width applies to MLP and CNN. |
| algorithm | finetune, er, ewc, derpp, lwf, afamr, joint, agem or icarl |
| epochs, batch_size, eval_batch_size, embedding_limit | Epochs per task, train and test batch sizes, maximum PCA samples |
| device, amp, threads, deterministic | auto, cpu or cuda. AMP operates on CUDA. Deterministic mode can reject unsupported kernels. |
| optimizer, lr, momentum, weight_decay, clip_grad | adamw or sgd, initial learning rate, SGD momentum, weight decay and global gradient norm limit |
| scheduler, min_lr | cosine over the stream or none. Joint restarts the schedule per stage. |
| capacity, byte_budget, replay_batch, replay_weight | Maximum retained items, optional hard replay tensor byte limit, draws per step and auxiliary loss coefficient |
| kd_weight, lwf_weight, temperature | AFAMR distillation coefficient, LwF coefficient and softmax temperature |
| ewc_lambda, fisher_decay, fisher_samples | Online penalty scale, previous precision multiplier and sample cap |
| der_alpha, der_beta | DER++ logit and label loss coefficients |
| ablation | full or a named component removal in ABLATIONS. Applied inside Learner after resolving configuration. |
| figures, keep_all | Export figures when complete and optionally copy each task checkpoint |
| mlflow, mlflow_uri | Enable optional tracking and set a tracking store URI. Default uses local SQLite. |

The remaining AFAMR weights, exploration, scoring batch, shift and balancing controls are specified in [afamr.md](afamr.md). A capacity of zero disables replay except for iCaRL, which needs one exemplar per class. Example command for byte-matched testing

```sh
python -m neuroretain train configs/mnist.yaml --set algorithm=derpp --set capacity=5000 --set byte_budget=158400 --set noise=0.2
```
