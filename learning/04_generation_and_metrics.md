# 4. Generation, and how we measure "same answer"

## From logits to text

After the last layer the model gives **logits**: 49,152 scores, one per vocabulary token, for "what comes next". Softmax turns them into probabilities.

To produce text, pick one token, feed it back in, and repeat. That's **autoregressive** generation: one full pass through the model per new token.

How to pick:
- **Greedy:** always take the highest score (argmax). **We use this**: it's deterministic, so two implementations can be compared token for token.
- **Sampling** (temperature, top-k, top-p) picks at random by probability. Chat apps use it for variety; it would make comparison impossible.

Two phases:
1. **Prompt processing:** run the prompt's tokens through, filling the KV cache.
2. **Decoding:** generate new tokens one at a time. **Tokens/s** here is the speed number everyone quotes, and the one we compare the chip on.

## Comparing two implementations of the same model

We have the PyTorch model, our C++ float model and our C++ integer model. "Do they agree?" can be measured several ways:

### Teacher forcing

Give every implementation the **same** token sequence (PyTorch's own output), and compare what each predicts at every position. Every position is then a fair test, even after an earlier disagreement.

### Top-1 agreement

The fraction of positions where both pick the same most likely next token.
- Easy to read, but harsh: when the top two tokens are nearly tied, a tiny difference flips the winner, even though both answers are fine.

### KL divergence

How different the two whole probability distributions are, not just the winner: `KL = Σ p·log(p/q)`.
- 0 means identical; ours is 0.26 for int8 and 0.03 for W8A16.
- It catches damage that top-1 misses.

### Perplexity

How surprised a model is by the actual text: `exp(average of −log p(correct next token))`. Roughly, "how many tokens it is choosing between" at each step. Lower is better.
- PyTorch scores 2.54 on our test text.
- If quantization raises it a lot (int8: 3.42), quality really dropped.

### Free-running match

Let each model generate greedily from the prompt on its own, and count how many tokens come out identical before the first difference.
- It's very strict: one flipped near-tie and everything after it differs, even if both texts read fine.

### Bit-exact

The strongest check, used between the **chip and the integer golden model**: every intermediate number must be identical, bit for bit. That's possible only because both use the same integer arithmetic (see [05](05_quantization.md) and [06](06_golden_model.md)).

## Our results (16 prompts, 1,167 positions)

| Comparison | Top-1 | KL | Perplexity (PyTorch: 2.536) |
|---|---|---|---|
| C++ float vs PyTorch | 100% | 0.000 | 2.536 |
| C++ integer, int8 activations (W8A8) | 91.35% | 0.256 | 3.42 |
| C++ integer, int16 activations (W8A16) | 95.37% | 0.027 | 2.61 |
