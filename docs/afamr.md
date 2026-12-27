# Adaptive Forgetting-Aware Memory Replay

This specification defines the experimental AFAMR variant in this repository. The brief named the components but supplied no equations. These formulas are implementation choices to test. They carry no claim of novelty or superior performance.

## When the learner can inspect examples

At the end of task $t$ the candidate set is the union of the previous replay buffer and the current task's training split. The supplied training label $y_i$ may be corrupt. All statistics below use these observed labels. The learner never receives corruption flags, corrected labels, validation images or test images. Once the update finishes, only the new bounded snapshot remains available to the learner. During the next task the engine draws from that snapshot. Scores stay fixed until the next boundary, so a newly observed drop can first affect replay in the following task.

## What is measured

The model runs in evaluation mode for scoring. Let $p_i$ be the posterior over all seen classes on the normally preprocessed image. The second posterior $q_i$ uses a horizontal shift to the right by **view_shift** pixels, filling the left border with the leftmost column. This probe is deterministic. A shift of zero reuses $p_i$.

* **Forgetting** uses the peak probability of the observed label on each retained example. Set $h_i = \max(h_i^{old},p_i[y_i])$, using only the current value on arrival. For each class $c$ with candidate indices $I_c$, compute

  $$F_c = |I_c|^{-1}\sum_{i\in I_c}(h_i-p_i[y_i]).$$

  New classes therefore start at zero. Confidence can drop simply because the classifier gained output columns. This is a replay heuristic. Reported accuracy-based forgetting is computed independently.

* **Prediction stability** uses $\operatorname{TV}(p,q)=\tfrac12\sum_k|p_k-q_k|$. For new items, $S_i = 1-\operatorname{TV}(p_i,q_i)$. For retained items, take the mean of this score and $1-\operatorname{TV}(p_i,p_i^{old})$. Pad the stored half-precision posterior with zero mass for new columns. Clamp the final stability to $[0,1]$.

* **Label reliability** starts at $r_i=(p_i[y_i]+q_i[y_i])/2$. On revisits use $R_i=\rho R_i^{old}+(1-\rho)r_i$ with **reliability_decay** $\rho$. A correct but difficult label can receive a low score. A memorized wrong label can receive a high score. This is a model agreement signal, with no calibration guarantee.

* **Feature diversity** uses unit-normalized penultimate activations $z_i$ and their within-class mean $\bar z_c$. Set $D_i=(1-\cos(z_i,\bar z_c))/2$. This favors coverage away from the central direction. Outliers can also score highly, so reliability modulates the result.

## Which items survive and how often they replay

Let $G_i=1-w_R+w_RR_i$ be the soft reliability gate. Use different scores for storage and replay.

$$U_i=G_i(1+w_DD_i)(1+w_SS_i)$$

$$P_i=G_i(1+w_DD_i)(1+w_FF_{y_i})(1+w_S(1-S_i))$$

Storage favors stable, plausible representatives. Within the retained set, lower stability increases replay priority. The class-level factor affects replay only. Rank by descending $U_i$ within each observed class and take one per class in rounds. Skip empty queues, randomize tie breaks and randomize the class order for any partial round. If the budget cannot hold one example per class, some classes disappear and cannot be recovered later. With **class_balance** disabled, retain the global top scores.

For $K$ retained examples and exploration probability $\epsilon$, draw independently with replacement from

$$\Pr(i)=(1-\epsilon)\frac{P_i}{\sum_j P_j}+\frac{\epsilon}{K}.$$

Use uniform draws if every priority is zero. A nonempty buffer always supplies exactly **replay_batch** items when sampled, even when $K$ is smaller. An empty buffer contributes no replay loss. Experience replay uses uniform random rankings and uniform draws under the same capacity, balancing policy and draw count.

## Training objective

For the current minibatch $B$ and replay minibatch $M$, both cross-entropies use the full seen-class head and average over examples in their respective batch. AFAMR minimizes

$$\mathcal L = \mathrm{CE}(B)+\lambda\,\mathrm{CE}(M)+\gamma T^2\,\mathrm{KL}(p_\mathrm{old}^T(B)\parallel p_\mathrm{student}^T(B)).$$

Here $\lambda$ is **replay_weight**, $\gamma$ is **kd_weight** and $T$ is **temperature**. When $\gamma>0$ and a previous task exists, freeze a copy of the model before head expansion. For distillation, take the old columns of the student, divide both models' logits by $T$ and normalize each over the old classes only. This term uses the current batch and omits the replay images. With $\gamma=0$ the engine creates no teacher for AFAMR.

## Scoring configuration

| YAML option | Default | Effect |
|---|---:|---|
| forgetting_weight | 2.0 | $w_F$ |
| stability_weight | 1.0 | $w_S$ |
| diversity_weight | 1.0 | $w_D$ |
| reliability_weight | 0.8 | $w_R$ in $[0,1]$ |
| exploration | 0.1 | $\epsilon$ in $[0,1]$ |
| reliability_decay | 0.5 | $\rho$ in $[0,1]$ |
| view_shift | 1 | Probe shift in pixels |
| score_batch | 256 | Images per evaluation pass during buffer update |
| class_balance | true | Round-robin allocation |

To ablate one score set its weight to zero. Setting **exploration** to zero removes the uniform component. These are behavioral ablations. Scoring and telemetry still execute, so such runs cannot isolate the compute cost of a component.

## What the byte limit covers

Both **capacity** and **byte_budget** apply to the committed replay snapshot. A null byte limit leaves the item limit in force. For a raw $C\times H\times W$ image and $L$ observed classes the effective size is the smallest of the available count, capacity and the integer number of records that fit.

| Record | Bytes per item |
|---|---:|
| ER, A-GEM or iCaRL exemplar | $CHW+8$ |
| AFAMR | $CHW+8+24+2L$ |
| DER++ | $CHW+8+5L$ |

DER++ here is a task-boundary variant. It records float32 logits under deterministic preprocessing for each newly admitted image at the end of its training task. Subsequent updates retain those original logits and pad new columns. A boolean mask excludes all unobserved columns from the regression term. Both the padded storage and the mask count toward the byte cap.

The image is uint8 and the observed label is int64. AFAMR retains six float32 scalars for peak, forgetting, stability, reliability, diversity and priority, plus a float16 posterior. All retained tensors own compact CPU storage. Runtime accounting uses the actual backing storage of every retained field. Features for AFAMR are transient. Model copies, optimizer state, temporary candidate scores, batches, Python object headers, allocator overhead and files on disk are outside the replay byte limit. Equal replay bytes alone cannot establish equal peak system memory. Record the model and method-specific costs separately and compare realized bytes alongside nominal limits.

## Optional baseline memory policies

A-GEM uses the same class allocation, random retention and uniform draws as ER. Its reference gradients therefore use only permitted exemplars.

iCaRL stores ranked exemplars per class. For a newly observed class with mean $\mu$ of normalized features, the $k$-th choice minimizes

$$\left\|k\mu-\sum_{j<k}z_{i_j}-z_i\right\|_2^2$$

over remaining candidates. The implementation updates a residual and performs one matrix–vector product per choice. It never forms a pairwise distance matrix. On later tasks each old class keeps the prefix of its ranked exemplars that fits its new quota. Prototype calculation can use these images with the updated encoder.

For this variant leave **class_balance** enabled. Both the image count and the byte budget must allow at least one exemplar per observed class, and each observed class must have at least one training example after corruption. The implementation rejects a missing prototype. For example, a 100-image cap cannot support a final 200-class iCaRL classifier.
