# Research protocol

## Design

Measure whether the proposed AFAMR policy changes retention at matched replay draws, item caps and, separately, byte caps. Specify the class order, number of increments, seeds, architecture, optimizer, augmentation, task lengths and primary outcome before comparing results. Reserve validation images from training for development. The supplied runs use fixed settings with no tuning. If selecting hyperparameters, use the stream's val views in a separate development study and freeze the choices before the final test run.

The global output axis grows in arrival order. Expansion copies prior rows and optimizer moments, initializes new rows and zeros their moments. New weights and shuffles use task-specific seeds. Evaluation runs against the entire seen head without a task mask. Test groups supply bookkeeping only. The engine gives each continual learner a current training view and its own state. No previous train view is reopened. The offline joint reference is explicitly separated and may read every seen training split. Source dataset caches exist outside the learner budget.

## Implemented variants

- Fine-tuning minimizes current cross-entropy. ER adds mean cross-entropy over a fixed uniform sample with replacement from class-balanced memory.
- AFAMR changes retention and drawing according to [the score definitions](afamr.md). Optional distillation adds temperature-squared KL from a frozen previous model on current images, restricted to old output columns.
- LwF uses the same distillation component and current cross-entropy with no stored examples.
- Online EWC estimates a diagonal empirical Fisher from individual observed-label log likelihood gradients on a seeded current subset. Decayed past precision is accumulated. The next loss adds half the configured coefficient times the precision-weighted squared displacement from the last boundary. New head rows start unconstrained.
- DER++ uses the same replay batch for supervised loss and masked mean squared logit matching. Stored targets come from the admission boundary. Replay inputs are unaugmented. This is a task-boundary variant.
- A-GEM computes an auxiliary reference gradient from uniform replay. For a negative dot product it subtracts the component along that gradient before clipping.
- iCaRL selects ordered class representatives by herding, shortens old prefixes and recomputes normalized class means. Binary cross-entropy uses the frozen sigmoid targets for old columns and the hard target for new columns, with fixed minibatch replay. Classification uses nearest mean in normalized feature space. Displayed softmax scores over negative squared distances are uncalibrated.
- Joint training starts from fresh weights at each stage and trains on the union of seen training sets. It has unrestricted data access and a larger training workload. Exclude it from resource-matched claims.

## Interpretation

Use final mean task accuracy as the primary endpoint and report forgetting, backward transfer, macro F1, class accuracies, timing and byte costs together. Noise changes training labels only. For a given seed, split and order, compare noisy runs against their own clean controls. Report uncertainty over seeds and the number of distinct orders. The plotted intervals concern condition means. To test an algorithm difference, compute paired seed differences before forming its interval. Treat multiple ablations as exploratory unless a multiple-testing plan is fixed.

A fixed item count can give AFAMR more bytes than ER. The bytes grid compares committed replay tensors with distillation disabled. Inspect realized size, since whole examples can leave unused space. Teacher, regularizer and prototype sizes are tracked separately. Total bytes represents the recorded additional algorithm state at the boundary before releasing the teacher. It excludes temporary activations, host process overhead and the raw data source. The replay timer excludes shared backward time. Repeat timings on an otherwise idle machine before drawing efficiency conclusions.

The small included runs validate execution. A one-epoch CIFAR check can produce near-chance outputs. No full-scale benchmark or literature-based novelty assessment was performed.
