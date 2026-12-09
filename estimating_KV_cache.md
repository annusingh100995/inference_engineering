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


-----------------------------------------------------------------------------
# Estimating Maximum Batch Size Based on GPU Memory

## 1. Understanding the Calculation

We want to calculate how many parallel requests a GPU can handle based on its available GPU memory.

The maximum batch size depends on:
1. Total GPU memory capacity.
2. Memory occupied by model weights.
3. Memory required by the KV cache for each request.

Let's use the Llama-2-7B model as an example.

### Given Information

| Attribute | Value |
|---|---:|
| Model weights (FP16/BF16) | 14 GB |
| KV cache per token | 0.5 MB |
| Maximum sequence length | 4,096 tokens |

We will compare two GPUs:

- A10: 24 GB GPU memory.
- L40S: 48 GB GPU memory.

## 2. Step 1: Calculate Available GPU Memory

First, subtract the memory occupied by model weights from the total GPU memory.

**Formula:**

Available GPU Memory = Total GPU Memory - Model Weight Size

**A10 (24 GB):**

```text
Available Memory = 24 - 14
                 = 10 GB
```

**L40S (48 GB):**

```text
Available Memory = 48 - 14
                 = 34 GB
```

This is the memory available for the KV cache and other inference requirements.

## 3. Step 2: Calculate KV Cache Memory Per Request

We already know that each token requires 0.5 MB of KV cache memory.

The maximum sequence length is 4,096 tokens.

Therefore, the KV cache memory required for one request is:

```text
KV Cache Per Request
= KV Cache Per Token × Maximum Sequence Length

= 0.5 MB × 4,096
= 2,048 MB
= 2 GB
```

**Result: Each request requires approximately 2 GB of KV cache memory.**

## 4. Step 3: Convert Available GPU Memory from GB to MB

Since our KV cache calculation is in MB, we need to convert the available GPU memory from GB to MB.

For this calculation, we use:

```text
1 GB = 1024 MB
```

**A10:**

```text
10 GB × 1024 = 10,240 MB
```

**L40S:**

```text
34 GB × 1024 = 34,816 MB
```

## 5. Step 4: Calculate Maximum Batch Size

Now we can calculate how many requests the GPU can process simultaneously.

**Formula:**

```text
Maximum Batch Size =
Available GPU Memory (MB) / KV Cache Memory Per Request (MB)
```

### A. A10 (24 GB GPU)

Available GPU memory = 10,240 MB.

KV cache required per request = 2,048 MB.

```text
Maximum Batch Size
= 10,240 / 2,048
= 5
```

The theoretical maximum batch size is **5 requests**.

### B. L40S (48 GB GPU)

Available GPU memory = 34,816 MB.

KV cache required per request = 2,048 MB.

```text
Maximum Batch Size
= 34,816 / 2,048
= 17
```

The theoretical maximum batch size is **17 requests**.

## 6. Final Comparison

| Attribute | A10 | L40S |
|---|---:|---:|
| Total GPU memory | 24 GB | 48 GB |
| Model weight size | 14 GB | 14 GB |
| Memory left | 10 GB | 34 GB |
| Memory left in MB | 10,240 MB | 34,816 MB |
| KV cache per request | 2,048 MB | 2,048 MB |
| Calculated maximum batch size | 5 | 17 |
| Hourly cost per chip (AWS) | $2 | $3.75 |

**Note:** The book's table lists batch sizes of 4 for A10 and 16 for L40S, while its calculations give 5 and 17, respectively. The reason for this difference is not specified.

## 7. Key Takeaways

- Model weights occupy GPU memory before inference begins.
- The remaining GPU memory is available for KV cache and other inference requirements.
- Longer sequences require more KV cache memory per request.
- Larger batch sizes require more KV cache memory.
- GPUs with more available memory can accommodate larger batch sizes, assuming the same model and sequence length.

The main idea is that **GPU memory capacity directly influences how many requests can be processed simultaneously.**

<img width="377" height="189" alt="image" src="https://github.com/user-attachments/assets/90d068af-31bc-452e-b6a6-8f3dd248fc96" />

We need to make sure we have enough memory beyond peak memory usage at the very end of the generation to avoid out-of-memory (OOM) errors.
