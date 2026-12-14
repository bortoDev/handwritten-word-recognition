[🇬🇧 English](journey.md) · [🇮🇹 Italiano](percorso.md)

# The journey, step by step

How I got to the final model: the phases, what I saw in each one, what I learned, and the practical
choices I made to stay on schedule. Numbers are validation CER unless I write "test"
(the hidden test set of the course evaluation server).

| Submission | Model | Test CER | Exact match |
|---|---|---|---|
| 1 | C033 (end of architecture search) | 7.9% | 83.1% |
| 2 | P030, 30 epochs | 6.6% | 84.5% |
| 3 | P030, 200 epochs on train + validation | **6.0%** | **86.6%** |

The course baseline was at 37% CER after 6 epochs.

## 1. Understand the code before changing it

Before changing anything I read the training cell line by line. What stuck with me:

- **Teacher forcing**: in training the decoder always receives the true previous characters
  (`prefix = sequence[:, :-1]`, `target = sequence[:, 1:]`). The **causal mask** stops it from looking ahead;
  otherwise it would just copy the next character.
- **The loss is summed and then divided by the number of real characters**, not averaged per batch:
  otherwise a batch with few characters would weigh too much.
- **AdamW vs Adam**: same update, only weight decay changes. In AdamW it is decoupled and equal for all
  weights; the decay per step is `lr·wd`, so changing the learning rate also changes the regularisation.

From here the rule I always followed: **one change at a time, several seeds, and a "real effect" only if
the difference is at least twice its variability** (ratio > 2).

## 2. A solid base

The first base used a CNN on the whole image instead of 19 hand-cut patches, AdamW, warmup + cosine
and 15 epochs: 11.3% CER, already far from the 37% start.

On this base I tried changes one at a time, with 3–5 seeds:

- **Weight decay 0.1** instead of 0.01: −0.5 points, 5 seeds out of 5. The first real effect.
- **LR 0.004** on top of WD 0.1: another −0.5 (10.5%). 0.006 and 0.008 were worse, so I stopped there.
- Label smoothing, dropout in the CNN, learnable positional encoding: **no gain** at that point.

## 3. A shortcut I did not submit

In parallel I had a "richer" pipeline with weight EMA, an auxiliary CTC loss, label smoothing and strong
augmentation. At 90 epochs it reached **3.5%**, much better than anything else at that time.

Comparing it at equal epochs (it was ahead at 10, 20 and 30 epochs) I understood that
**the advantage came from regularisation, not from the epochs**. I did not submit it because I did not
know EMA and auxiliary CTC well enough to explain them. But it showed me where to look next.

## 4. Architecture search with Optuna

I let Optuna (TPE) choose structure and hyperparameters together: model size, encoder and decoder
layers, activation, CNN, LR, WD, warmup. Always 30 epochs, always within the export limits
(≤ 2000 nodes, ≤ 20 MiB).

Ideas I added along the way:

- **Escapes**: after 12 proposals without a record, the search explores a distant region for a while
  instead of refining the same one.
- **Excluded region**: with **warmup 0 training collapsed 11 times out of 11**. I excluded only regions
  that almost always collapsed, not those that were merely bad.
- **Minimum node count** (≥ 1600): to search near the limits, where there is more capacity.
- **Repeated layers**: the same layer applied twice (shared weights). Compared with two distinct layers the
  CER was the same (5.09 vs 5.22%, noise) but it saved about 3 MiB.

Interesting correlations from the analysis of the trials:

- **The learning rate alone explained about 74% of the CER variance.**
- **CER at epoch 10 already correlates strongly with the final one** (rho 0.72): this is why I could stop
  bad trials early (pruning).
- **GELU** was the best: 5.6% mean, vs 9.3% for the mixed activation and 10.6% for ReLU.
- **A spurious correlation**: MiB and CER looked related (rho −0.71), but within each period of the search
  the correlation disappeared. Later trials were both bigger and better tuned. A classic confounder, seen live.
- The 10 best trials were all within 0.3 points: **below that it is seed noise**, not a better structure.

## 5. The mixed activation and a bug found by chance

I tried a "mixed" activation: in each layer's feed-forward, a learned combination of 7 activations
(softmax over weights). Reading the weights from the checkpoints, **the encoder chose SiLU or GELU on its
own**, more clearly in deeper layers.

In the decoder the weights stayed uniform, as if it learned nothing. It was the symptom of a **bug**:
`nn.Transformer` builds the decoder layers with a deep copy, and with my PyTorch version the copy reset
the activation to ReLU. **The decoder had always used ReLU**, whatever activation I chose.

I fixed it by passing the activation as a string and re-ran the best models: **same CER as before**
(differences below 0.2 points). The bug did not matter much, but without the mixed-activation weights I would
never have noticed it.

## 6. Where to spend the MiB

With spare MiB I tried spending them in different places:

- **in the decoder** (more distinct layers, or a larger feed-forward): no improvement;
- **in the CNN** (64-128-256 channels instead of 32-64-128): −0.2 points, the only thing that helped.

Conclusion: **the MiB belong in the CNN, i.e. in "seeing" better, not in the decoder.**
This guided everything that came after.

## 7. Data augmentation

I wrote the augmentation myself: zoom 0.90–1.00, rotation up to 2°, light and rare stroke-thickness
changes, fixed left edge, no mirroring (a mirrored word is no longer a word).

Then Optuna searched only the augmentation parameters on 3 fixed structures, starting from my values,
from half of them and from 1.5×. Results:

- **the light version (half my values) was the best** on average;
- **it helped mostly the wide CNN** (4.64 → 4.35%), little the others;
- **it did not reduce the train/validation gap**: train CER stayed below 0.35%.

So augmentation alone did not fix overfitting. I stopped this phase early to understand why.

## 8. The real problem: the decoder learns the vocabulary

Looking at errors by word type, the most interesting finding of the whole project came out:

- validation words **never seen in training** are 8.8% of the words but **37% of the errors**
  (13% CER on them);
- the training set has only 7,777 distinct words, and **the 100 most frequent cover 52%** of it;
- the decoder, **without looking at the image**, guessed 33–37% of the characters: it had become a small
  language model;
- transformer dropout was 0 in all my bases.

In practice the model was not overfitting the images but the words: it "remembered" them instead of reading them.

## 9. Levers against memorisation

So I added six levers, all active together in the search:

- **token dropout** (0.1–0.3): randomly hides characters of the decoder prefix, so the decoder must look at the image;
- **label smoothing** (0.06–0.2);
- **decoder dropout** (0.15–0.5) and **transformer dropout** (0.05–0.3);
- **synthetic words** (10–50% of each batch): two real words from the batch glued side by side
  ("of" + "them" → "ofthem"). Real handwriting, but a letter sequence the decoder cannot know by heart;
- **rebalancing** (0.05–0.3): very frequent words are sampled less often.

I also changed the Optuna objective: **50/50 mean of total CER and CER on unseen words**,
because the hidden test set behaves more like the latter.

What came out:

- **token dropout** alone was the best single lever on CER (4.35 → 4.07%);
- **label smoothing alone made things worse**; it worked only together with the others;
- **all together** gave the best CER on unseen words (10.9 → 8.6%);
- **too much regularisation** hurts (decoder dropout 0.5 + smoothing 0.2: 4.67%);
- **without augmentation about one point is lost**, so here augmentation really mattered.

Combining this with the lesson of section 6 gave the **wide** family: a very wide CNN (96-192-384) and a
small decoder (one layer applied 4 times, about 4 MiB). The best, **P030, reached 3.76%, with 7.6% on unseen words.**
4-level CNNs and d_model above 256 were always worse.

## 10. Checks before choosing

With one seed the noise was about ±0.35 points, too much to choose among the top ones. I re-ran the 6 best with
a second seed: **P030 stayed the best** (mean 3.82%, unseen words 7.76%). Two variants with even more MiB in the
CNN did not beat it.

The error analysis of P030 said:

- **memorisation had almost disappeared**; what remained were real reading errors (a/o, m/n, r/n, apostrophe/comma);
- **about 24% of the errors cannot be fixed**: wrong labels, ambiguous capitals and punctuation. Without them
  P030 would be around 2.9%. I chose not to add ad-hoc fixes;
- two different models get different words wrong: always picking the right answer between P030 and another
  structure would give 2.6%.

![Words wrong for all models with the same prediction](../img/same_error_all_models.png)

## 11. Final training and export

At 30 epochs the cosine LR reaches zero and training stops there; in the richer pipeline going from 30 to 90
epochs had given −17%. So I ran P030 for **200 epochs** twice:

- **train only**, keeping the best checkpoint on validation: **3.25%** (3.43% after ONNX export).
  This was the check that the long run was healthy;
- **train + validation**, keeping the last epoch: the submitted one (**6.0% test CER, 86.6% exact**).

The export had a surprise: the first ONNX of P030 passed every local check, but the evaluation server
refused it ("could not run this model"). The most likely cause was the server's GPU memory limit (512 MiB):
the wide CNN at full resolution, recomputed at every decoding step, barely fit. **Splitting the CNN into
chunks inside the exported graph** made it pass. For every model the test CER stays 2–3 points above validation.

## 12. Managing time and machines

All of this happened in a few days, on four very different GPUs:

- **desktop PC** (GTX 1050 Ti): ran the queue and the searches;
- **laptop** (Radeon 780M with ROCm): slow (510–880 s per epoch), but useful as a random explorer for Optuna;
- **Colab** T4, then L4 (about 2.2× the T4) and A100.

The practical choices that saved the most time:

- **A shared job queue** (cloud storage, plus SSH from laptop to desktop): each machine took the next trial,
  no distributed training.
- **Cross-GPU calibration**: before a new GPU joined the search I re-ran a known trial and compared.
  I never mixed numbers from different GPUs without this check.
- **Pruning**: clearly worse trials stopped at epoch 20 (more than 15% above the median).
- **Budget**: the A100 cost about 9.6 compute units per hour. I kept about 45 aside for the final runs.
- **More runs in parallel on the A100 helped little**: 4 runs together gave only +7% throughput, because the
  bottleneck was the CPU preparing the batches, not the GPU.
- **Cutting**: augmentation search from 20 to 7 proposals, a third seed cancelled, stop to comparison trials the
  evening before the final training.

Accidents taught something too: a Windows Update reboot killed a run halfway (hence checkpoints and automatic
resume), and a duplicated id in the queue stalled the desktop for 5 hours (hence checked unique ids).

## 13. What I take away

- Regularisation matters more than epochs and model size.
- Before regularising at random, find out **what** the model is memorising: here it was not the images, it was the words.
- Put capacity where it helps: in the CNN, not in the decoder.
- A correlation can come only from the period in which you ran the trials.
- Below seed noise you choose nothing: you need more seeds.
- A model's internal weights (like those of the mixed activation) can reveal a bug that metrics do not show.
- A model that works locally may not run where it will be evaluated: test it under the same conditions.
