# Estimating KV Cache Size

## 1. What Is KV Caching?

KV caching is an optimization technique that trades GPU memory space for much faster serving performance by caching intermediate results.

During model inference, intermediate results are cached so that the model can reuse them when generating the next token, instead of repeating the same computations.

This improves serving performance by avoiding redundant computations.

Therefore, GPU memory must have enough capacity to store:

1. Model weights.
2. KV cache.
3. Intermediate computations.

<img width="206" height="156" alt="image" src="https://github.com/user-attachments/assets/88d9b704-7776-4f21-a678-ec57c144c654" />


## 2. Calculating KV Cache Size Per Token

The formula for estimating the KV cache size for each token is:

**KV cache size per token =**

```text
2 × Number of Layers
  × Number of Attention Heads
  × Head Dimension
  × Data Type Size
```

The factor 2 represents the Key (K) and Value (V) caches.

### Example: Llama-2-7B

Llama-2-7B has the following configuration:

- Number of layers: 32
- Number of attention heads: 32
- Head dimension: 128 (4096 / 32)
- Data type: FP16 (2 bytes)

Using the formula:

```text
KV cache size per token
= 2 × 32 × 32 × 128 × 2
= 524,288 bytes
= 0.5 MB
```

Therefore, **each token requires approximately 0.5 MB of KV cache memory**.

## 3. Calculating Total KV Cache Size

Now that we know the KV cache size per token, the next question is: how many tokens do we need to cache?

The maximum number of tokens can be calculated using:

```text
Maximum Tokens = Maximum Batch Size × Maximum Sequence Length
```

### A. Maximum Batch Size

Maximum batch size determines how many parallel users or requests a single model instance can process at a time.

### B. Maximum Sequence Length

Maximum sequence length limits the total length of the input and output tokens.

Therefore, when processing more requests simultaneously and dealing with longer prompts or longer generations, the total KV cache memory requirement increases.

### Total KV Cache Formula

```text
Total KV Cache = KV Cache Size Per Token × Maximum Number of Tokens

Or:

Total KV Cache = KV Cache Size Per Token
                 × (Maximum Batch Size × Maximum Sequence Length)
```

## 4. Example Calculation

Suppose we use Llama-2-7B to summarize long paragraphs with the following configuration:

- Maximum sequence length: 4,096 tokens
- Batch size: 16 requests
- KV cache per token: 0.5 MB

**Calculation:**

```text
Total KV Cache
= 0.5 MB × 4,096 × 16
= 32,768 MB
= 32 GB
```

Therefore, the total KV cache requirement is approximately **32 GB**.

This is even larger than the model weights themselves, which require approximately 14 GB in FP16/BF16 format.

That’s even bigger than the model itself, which was now 14 GB!
