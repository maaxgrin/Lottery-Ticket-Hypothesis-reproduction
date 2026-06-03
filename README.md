# Reimplementation of the Lottery Ticket Hypothesis

This repository reimplements the lottery-ticket procedure from Frankle and
Carbin's paper, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural
Networks*, on two models:

1. a simplified fully connected MNIST classifier;
2. a character-level mini GPT adapted from a CentraleSupelec course project.

The experiments implement iterative magnitude pruning:

```text
initialize dense model
train dense model
prune the smallest active weights by magnitude
reset the surviving weights to their original initialization
train the masked subnetwork
repeat
```

The baseline uses the same pruning mask with a different random initialization.

## Results

### MNIST MLP

The MNIST model is a fully connected classifier:

```text
784 -> 300 -> 100 -> 10
```

The final MNIST experiment is run over ten seeds. Each seed has its own dense
initialization, pruning trajectory, sparse ticket, and reinitialization
baseline.

![MNIST multi-seed pruning summary](results/mnist/bars_std.png)

We can see that the original lottery-ticket initialization remains more stable
than the same sparse mask trained from a new random initialization. The gap
becomes more and more important as the network becomes highly sparse.

### Character-Level Mini GPT

The GPT model is a small character-level transformer trained on a Shakespeare
text corpus. The metric is validation cross-entropy.

Architecture:

```text
character embedding
6 transformer blocks
single-head causal self-attention
linear ReLU feed-forward layer
final vocabulary projection
```

![GPT multi-seed pruning curve](results/gpt/curve_std.png)

We can see again that the ticket keeps a lower validation loss across the
pruning trajectory. The reinitialized baseline degrades faster, suggesting that
the original initialization is important for this sparse GPT setting as well.

Related work such as
[Stabilizing the Lottery Ticket Hypothesis](https://arxiv.org/abs/1903.01611)
and
[Pruning Neural Networks at Initialization: Why are We Missing the Mark?](https://arxiv.org/abs/2009.08576)
suggests that, especially at larger scale, winning tickets are difficult to
identify directly at initialization.

## Reproduce

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the final MNIST experiment:

```bash
python3 src/run_mnist_multiseed.py \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --rounds 18 \
  --selected-rounds 0,3,7,12,15,18 \
  --epochs-per-round 5 \
  --results-dir results/mnist
```

Run the final GPT experiment:

```bash
python3 src/run_gpt_multiseed.py \
  --seeds 0,1,2,3,4 \
  --rounds 18 \
  --selected-rounds 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18 \
  --iterations-per-round 100 \
  --batch-size 256 \
  --eval-batches 20 \
  --results-dir results/gpt
```

Regenerate figures:

```bash
python3 src/plot_mnist_multiseed.py \
  --summary results/mnist/summary.csv \
  --output-dir results/mnist

python3 src/plot_gpt_multiseed.py \
  --summary results/gpt/summary.csv \
  --output-dir results/gpt
```

## Files

```text
src/             training, pruning, baseline, and plotting scripts
data/gpt/        character-level GPT text dataset
results/mnist/   final MNIST summaries and figures
results/gpt/     final GPT summaries and figures
```
