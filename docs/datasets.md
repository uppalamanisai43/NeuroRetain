# Dataset preparation

Run all commands from the project root after installing dependencies. To populate
the cache without training, run

```sh
python -c "from neuroretain.data import make_stream; s = make_stream(dict(dataset='mnist', data_dir='data', download=True)); print(s.order, s.tasks, s.shape)"
```

Set `download: false` to reuse a populated cache offline. Relative paths under
`data_dir` resolve from the process working directory. Keep a single cache per
machine and avoid concurrent downloads to it. Substitute any dataset key below
for `mnist` in the preparation command.

| YAML name | Layout under the cache | Raw shape | Classes |
|---|---|---|---|
| `mnist` | `MNIST/raw/` | 1 × 28 × 28 | 10 |
| `fashion_mnist` | `FashionMNIST/raw/` | 1 × 28 × 28 | 10 |
| `cifar10` | `cifar-10-batches-py/` | 3 × 32 × 32 | 10 |
| `cifar100` | `cifar-100-python/` | 3 × 32 × 32 | 100 |
| `tiny_imagenet` | `tiny-imagenet-200/` | 3 × 64 × 64 | 200 |

For offline MNIST preparation, place all four **uncompressed** IDX files under
`MNIST/raw/`. Use the standard filenames beginning with `train-` and `t10k-`
and ending in `images-idx3-ubyte` and `labels-idx1-ubyte`. The
[Fashion-MNIST files](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)
use the same names in the separate directory above. The two CIFAR loaders
use the official [Python archives](https://www.cs.toronto.edu/~kriz/cifar.html).
For offline access, extract the appropriate Python archive directly into the
cache. CIFAR-100 uses fine labels.

### Tiny ImageNet

Download uses the [Stanford archive](https://cs231n.stanford.edu/tiny-imagenet-200.zip)
with a [Zenodo fallback](https://zenodo.org/records/10720917). The downloader
checks the published MD5 `90528d7ca1a48142e341f4ef8d21d0de` for file integrity.
For offline use, extract the original directory unchanged. Keep `wnids.txt`,
`words.txt`, `train/<wnid>/images/`, `val/images/` and `val/val_annotations.txt`
together. Avoid scripts that reorganize the original validation images.
Class IDs index the **sorted** list of WordNet IDs. The loader decodes JPEGs
on demand and converts grayscale examples to RGB.

For this dataset only, the evaluation split is the official **labeled
validation split**. The challenge test partition has no public labels in the
archive and is ignored. The project derives its own model selection split
from the official training partition. Report this distinction in comparisons.

## Splits and labels

1. The stream permutes original integer class IDs with NumPy's
   `default_rng(order_seed)`. A null `order_seed` uses `seed`. Supply an explicit
   `class_order` containing every original ID exactly once to override this.
   To separate effects of model initialization and class order, hold
   `order_seed` fixed across seeds. The seed also controls data splits.
2. The stream splits consecutive classifier columns into `tasks` groups with
   `numpy.array_split`. Earlier groups get any remainder. For column *j*,
   `stream.order[j]` is the original ID and
   `stream.classes[stream.order[j]]` gives its display name. Tasks only define
   which examples arrive together and how metrics are grouped.
3. Each original class has independent reproducible permutations for official
   training and test examples. The first `round(val_fraction * n)` training
   examples form a clean validation split, clamped to leave at least one example
   on each side for positive fractions. Zero disables validation. The stream
   caps the remaining training examples at `train_per_class` and the official
   test examples at `test_per_class`. Both caps accept null to keep all examples.
   Different caps select nested subsets at fixed seed.
4. Within each current task the stream selects exactly
   `round(noise * task_train_size)` training positions without replacement
   using a dedicated seed. Each selected label changes to a uniformly sampled
   different class in the same task. A binary task therefore swaps the two
   labels at those positions. Noise is fixed across epochs. Positive noise
   requires two or more classes in every task. Noise experiments evaluate on
   the same clean held-out data. An observed-label histogram can differ from
   the original class distribution.
5. Storage and replay use raw CHW unsigned bytes. The transform converts
   batches to float32 on their destination device and divides by 255. No
   statistics are fitted on validation, test or future classes. When
   `augment: true`, training independently translates each image by a random
   crop after zero padding (`crop_padding` defaults to 2 pixels). RGB images
   can also flip horizontally with `flip_probability` (default 0.5).
   Validation, test and prediction always skip augmentation.

Do not use test scores for adaptive replay, stopping or hyperparameter
selection. Choose settings on the validation split before evaluating the
predeclared test protocol.
