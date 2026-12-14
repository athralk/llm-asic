# 1. Tokens and embeddings: how text becomes numbers

A neural network only does arithmetic on numbers. Before SmolLM2 can read anything, the text has to become a list of integers (**tokens**), and each integer has to become a vector of numbers (**an embedding**).

```
"Once upon a time"  ──tokenizer──►  [6403, 1980, 253, 655]  ──embedding table──►  4 vectors of 576 numbers
```

## The tokenizer

A **token** is a piece of text: a word, part of a word, a space plus a word, or a single character. SmolLM2 has a fixed **vocabulary** of 49,152 tokens, each with an id (0 to 49,151).

Why not just use characters or whole words?
- **Characters:** very long sequences (slow, since every token costs one full pass through the model).
- **Whole words:** a huge vocabulary, and unknown words break it.
- **Sub-word pieces** sit in between. Common words are one token; rare words are a few pieces.

### BPE (byte-pair encoding): how the vocabulary was made

When the model's creators built the tokenizer, they:
1. started with the 256 possible bytes as the first tokens;
2. counted which pair of neighbouring tokens appears most often in a huge pile of text (say `t` + `h`);
3. merged that pair into a new token (`th`) and wrote the merge down;
4. repeated, about 48,900 times.

The result is the vocabulary, plus an ordered list of **merges** (`tokenizer.json`).

**Encoding** a new text replays those merges. Start from bytes, then keep applying the earliest-learned merge that fits, until none fits.

### Details SmolLM2 adds

- **Pre-split before BPE:** text is first cut into chunks (words, numbers, punctuation, spaces) so merges never cross word boundaries. In this tokenizer every **digit is its own token**: `2024` → `2`,`0`,`2`,`4`. That makes arithmetic easier to learn.
- **Spaces belong to the next word:** `" upon"` is one token, shown as `Ġupon` in the vocabulary (`Ġ` stands for a space).
- **Special tokens** such as `<|endoftext|>` (id 0) mark boundaries. We don't add one at the start, and neither does Hugging Face for this model.

Our C++ tokenizer (`gold/src/tokenizer.cpp`) produced exactly the same token ids as Hugging Face's on all 16 test prompts.

## The embedding table

The table has one row per token: **49,152 rows × 576 numbers**. Token id 6403 ("Once") picks row 6403. That row is the token's starting vector.

These 28.3 million numbers (21% of the model) are **learned in training**. Tokens with related meanings end up with similar vectors, because that helps the model predict text.

## Tied embeddings: the same table at the end

At the end of the model, it must score every possible next token. SmolLM2 **reuses the embedding table** for this. The final vector is multiplied (dot product) with all 49,152 rows, giving one score per token: the **logits**.

Reusing the table is called **tied embeddings**. It saves 28 million parameters, which matters a lot in a small model.

For the chip, that means the same weights serve twice per token:
- once to look up the input token (one row, cheap);
- once to score the output (all rows, 28.3M multiply-adds: about 21% of the work per token).
