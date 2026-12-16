## Why Do We Need Batching in Real-Time Serving?

LLM serving consists of two phases: **prefill** and **decode**.

### 1. Prefill Phase

During prefill, the model processes and understands the input prompt.

- All tokens in the input prompt can be processed in parallel.
- This can achieve high arithmetic intensity.
- As a result, prefill can become compute-bound.

### 2. Decode Phase

During decode, the LLM generates one token at a time.

- Because of the autoregressive nature of generation, tokens are generated sequentially.
- Decode has low arithmetic intensity and is therefore memory bandwidth-bound.

<img width="757" height="118" alt="image" src="https://github.com/user-attachments/assets/4f256b7e-45d3-4f7f-8315-838e93cdb3ef" />


### 3. How Batching Helps During Decode

Consider three input prompts: `prompt1`, `prompt2`, and `prompt3`.

Instead of sending each prompt to the model separately, we can batch all three requests together.

During the decode phase:

- The model still generates only one token per request per iteration.
- However, because we are processing three requests together, we can generate three new tokens in one go: one for each request.
- We are still reading the model weights once, but performing more calculations and generating more tokens.

This artificially increases arithmetic intensity because the same model weights are used to perform more calculations.

<img width="768" height="283" alt="image" src="https://github.com/user-attachments/assets/d977b0bb-bddb-4e5d-8f2e-212dc9839af2" />


### 4. Summary

Batching is especially effective during the decode phase, where the model generates one token at a time.

By grouping multiple requests together, batching:

- Increases overall throughput.
- Improves GPU FLOPS utilization.
- Increases arithmetic intensity by performing more calculations while reading the model weights.
