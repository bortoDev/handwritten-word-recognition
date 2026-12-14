<p align="center">
  🇬🇧 <b>English</b> · 🇮🇹 <a href="README.it.md">Italiano</a>
</p>

# Handwritten word recognition with a CNN + Transformer

A model that reads a handwritten English word from a 32×160 grayscale image (IAM dataset).
I built it as a university assignment for a Machine Learning course (2026). The model was scored on a hidden test set.

| | Test CER | Exact match |
|---|---|---|
| Starting baseline (6 epochs) | ~37% (validation) | – |
| End of my architecture search | 7.9% | 83.1% |
| **Final model** | **6.0%** | **86.6%** |

## The constraints

The interesting part of the task was the box the model had to fit in. The trained model had to be exported to a
**single ONNX file** with:

- **at most 2000 graph nodes**;
- **at most 20 MiB** of weights;
- **no loops or conditionals** in the graph (no `If`, `Loop`, `Scan`), opset 13–18;
- fixed input `[B, 1, 32, 160]` and output `[B, 19, 81]` (up to 19 characters, 81 symbols).

Two limits pull in different directions: MiB limit the *parameters*, nodes limit the *computation written in the graph*.
Most of the design choices below come from playing these two limits against each other.

## 1. Looping over Transformer layers

I made the order of the Transformer layers a parameter: for example `ORDINE_DECODER = [1, 1, 1, 1]` means
"apply decoder layer 1 four times", with the same weights each time. Any order is allowed (`[1, 2, 1, 2]`, `[1, 1, 2]`, ...),
and the architecture search could choose it.

```python
for numero in ORDINE_DECODER:                      # e.g. [1, 1, 1, 1]
    hidden = self.transformer.decoder.layers[numero - 1](
        hidden, memory, tgt_mask=causal_mask, tgt_key_padding_mask=prefix.eq(PAD))
```

What I learned:

- **A repeated layer worked as well as two distinct layers** (5.09% vs 5.22% CER, within seed noise) and **saved about 3 MiB**.
- **A repeated layer is free in MiB but not in nodes.** The graph has no loops, so every application of a layer is written
  out again in the ONNX graph. Each decoder pass costs about 388 nodes, each encoder pass about 163.
  So with weight sharing the **node limit**, not the MiB limit, decides how deep the model can be.
- Nodes became the scarce resource, so I also saved them in the export: turning every `Constant` node into a graph
  initializer gives the same computation with **hundreds of nodes fewer**.
- This freed MiB for the place where they mattered (section 3). The final model uses **one encoder layer applied 2×**
  and **one decoder layer applied 4×**: the whole decoder costs only about 4 MiB.

## 2. Letting the network choose its activation

Instead of choosing an activation function myself, I let the network learn it. In the feed-forward block of each
Transformer layer I replaced the activation with a **learned mix of 7 functions** (ReLU, GELU, SiLU, LeakyReLU, ELU, Mish, tanh):

```python
pesi = torch.softmax(self.logit, dim=0)          # one learned weight per activation, sum = 1
uscita = sum(p * f(x) for p, f in zip(pesi, self.funzioni))
```

The weights start equal, so at the beginning every function counts the same. Then I read them from the checkpoints:

- in the **encoder** the network **picked SiLU or GELU on its own**, and the choice became **sharper in deeper layers**;
- in the search, GELU was then the best fixed choice: 5.6% mean CER, vs 9.3% for the mix and 10.6% for ReLU.
  The mix was useful as a *probe* to find the right activation, not as the final activation;
- in the **decoder** the weights stayed uniform, as if it learned nothing. That was the symptom of a **bug**:
  `nn.Transformer` builds its decoder layers with a deep copy, and with my PyTorch version the copy reset the activation
  to ReLU. **The decoder had always used ReLU**, whatever I set. No metric showed it; the weights did.
  After the fix the CER did not change much (under 0.2 points), but every later comparison was fair.

## 3. A wider CNN beats a bigger decoder

With spare MiB I tried spending them in different places, two seeds each:

| Where the extra MiB went | Mean CER |
|---|---|
| reference (2+2 layers, CNN 32-64-128) | ~5.0% |
| more distinct decoder layers (3+1) | 5.17% |
| larger decoder feed-forward (2048, then 2688) | 5.12%, 5.08% |
| **wider CNN (64-128-256)** | **4.81%** |

**MiB in the decoder gave nothing; MiB in the CNN, i.e. in "seeing" better, helped.**
Following this, the final model has a very wide CNN (**96-192-384** channels) and the small shared decoder of section 1.
I also tried even wider CNNs and 4-level CNNs: they were not better.

## 4. Error analysis: the model was memorising words, not reading them

Augmentation did not close the gap between train (< 0.35% CER) and validation. So I looked at **which** words the model
got wrong:

- validation words **never seen in training** were 8.8% of the words but **37% of the errors**;
- the training set has only 7,777 distinct words, and the 100 most frequent cover 52% of it;
- given **no image at all**, the decoder still guessed 33–37% of the characters.

The decoder had become a small language model of the training vocabulary. So I added levers aimed at that problem:

| Lever | Idea |
|---|---|
| Synthetic words | glue two real words of the batch ("of" + "them" → "ofthem"): real handwriting, unknown letter sequence |
| Rebalancing | sample very frequent words less often |
| Token dropout | randomly hide characters of the decoder prefix, so it must look at the image |
| Decoder / transformer dropout, label smoothing | classic regularisation, tuned together with the rest |

I also changed the search objective to the mean of total CER and **CER on unseen words**, because the hidden test set
behaves more like the latter. On the same structure, all levers together took unseen-word CER from 10.9% to 8.6%;
with the wider final structure it reached **7.6%**. The final model keeps synthetic words (40% of each batch),
rebalancing and a little label smoothing; for that structure the search set token and transformer dropout to 0.

![Synthetic words](img/synthetic_words.png)

The error analysis of the final configuration (30-epoch run) said:

- **memorisation had almost disappeared**; the remaining errors are real reading errors: a/o, m/n, r/n, apostrophe/comma;
- **about 24% of the errors cannot be fixed**: wrong labels, ambiguous capitals and punctuation. Without them the
  validation CER would be about 2.9% instead of 3.8%;
- **different models get different words wrong**: always taking the right answer between two of my best models
  would give 2.6%, so there is still room in the variance between runs.

![Words that all models got wrong in the same way](img/same_error_all_models.png)

## Other things I learned

- **A spurious correlation, seen live.** Model size and CER looked correlated (rho −0.71), but the correlation
  disappeared inside each period of the search: later trials were both bigger and better tuned.
- **Seed noise first.** Single-seed noise was about ±0.35 points, and the 10 best trials were within 0.3. I counted an
  effect as real only when it was more than twice its variability, and re-checked the finalists with a second seed.
- **The learning rate alone explained about 74% of the CER variance**, and the CER at epoch 10 already predicted the
  final one (rho 0.72). This made early stopping of bad trials safe.
- **Test where it will run.** The first export passed every local check but was refused by the evaluation server,
  most likely for its 512 MiB GPU memory limit. Running the CNN in chunks inside the ONNX graph fixed it.

## Final model

- **CNN** on the full image: residual blocks, 96-192-384 channels, SiLU, learned 2×2 pooling, dropout 0.2.
  The last pooling reduces only the height, so each column becomes one of 40 tokens.
- **Transformer encoder–decoder**: d_model 256, 8 heads, feed-forward 768, GELU, learnable positional encoding,
  1 encoder layer × 2, 1 decoder layer × 4.
- **Training**: AdamW, warmup + cosine LR, teacher forcing, GPU data augmentation (geometry, elastic distortion, stroke
  thickness, blur, background, contrast, noise; halved in the last 20% of epochs), synthetic words, rebalancing,
  200 epochs on train + validation.
- **Inference**: greedy autoregressive decoding. 1917 ONNX nodes, about 18 MiB.

## Method

- **Architecture and hyperparameter search with Optuna (TPE)**, with pruning at epoch 20, an excluded region where
  training always collapsed (warmup 0: 11 collapses out of 11) and "escapes" to distant regions after 12 trials without a record.
- **Four GPUs at once** (GTX 1050 Ti, Radeon 780M with ROCm, Colab T4/L4/A100) through a shared job queue, with
  checkpoints and automatic resume. Each new GPU was calibrated on a known trial before its numbers were used.

The full story, step by step and with all numbers: [docs/journey.md](docs/journey.md).

## Repository

```
notebook/HTR.ipynb   training notebook of the final model (comments in Italian)
docs/journey.md      the whole process, step by step (Italian: docs/percorso.md)
img/                 synthetic words and error analysis
```

To run the notebook: open it in Colab or locally with PyTorch and a GPU. The first cell downloads the preprocessed
IAM word crops and the helper library provided with the assignment. 30 epochs reach about 3.8% validation CER;
200 epochs take about 12 hours on an L4. The trained model is not included.

## Credits

The starting baseline notebook, the helper library and the evaluation server were provided with the assignment.
The changes and analyses described here are my own work.

**Dataset:** U.-V. Marti and H. Bunke, *The IAM-database: An English Sentence Database for Off-line Handwriting
Recognition*, IJDAR 5, 39–46 (2002). IAM Handwriting Database 3.0, CC BY-NC 4.0. No data is stored in this
repository; the images in `img/` show a few word crops for illustration.
