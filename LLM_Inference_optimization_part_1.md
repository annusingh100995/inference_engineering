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

- Increases overall throughput.
- Improves GPU FLOPS utilization.
- Increases arithmetic intensity by performing more calculations while reading the model weights.

## Dynamic Batching in Online Inference

### 1. Static Batching

In static batching, the server waits for incoming requests to fill a predefined batch size before processing them.

### 2. Dynamic Batching

Dynamic batching is when the server groups incoming requests together at inference time based on predefined logic to balance latency and throughput.

This is mostly controlled by:
- Maximum batch size.
- Maximum delay time.

<img width="382" height="118" alt="image" src="https://github.com/user-attachments/assets/75e5dc7a-177e-439d-b348-a1306784490c" />


### 3. Why Is Dynamic Batching Important for LLM Serving?

LLM serving can have requests with varying input and output lengths.

Because requests can take different amounts of time to finish, uneven request lengths can cause significant GPU idle time.

For example, consider three requests:

- Requests 1 and 2 finish earlier.
- Request 3 takes longer to finish.
- Requests 1 and 2 have to wait for request 3 to finish before the batch can complete.

This leads to GPU idle time and inefficient resource utilization.

### 4. Continuous Batching (Inflight Batching / Iterative Batching)

To solve this issue in LLM serving, **continuous batching**, also known as **inflight batching** or **iterative batching**, is used.

Continuous batching adds requests to the backend model and groups them dynamically, without waiting for a fixed batch size or time window.

<img width="371" height="117" alt="image" src="https://github.com/user-attachments/assets/15e60fa6-c195-40d1-95b7-7e9ca149b26f" />


In other words:

- When one running request in the batch finishes, a queued request can be added to the batch immediately.
- The batch does not need to wait for all existing requests to finish before accepting new requests.

### 5. Considerations for Continuous Batching

**1. Maximum Batch Size**

Controls the maximum number of requests the model can process at a given time.

**2. Maximum Number of Batched Tokens**

Provides more granular control at the token level.

It controls the total number of tokens that the scheduler allows in a batch.

If the scheduler receives a few very long requests that reach the maximum token limit, it will prevent additional requests from joining the batch.

### 6. Maximum Token Count: Prefill vs Decode

The key constraint differs between the prefill and decode phases:

- **Prefill:** The maximum number of batched tokens is the key constraint because input prompts are much longer.
- **Decode:** Parallelism is typically capped by the maximum batch size.

It is important to set the maximum number of batched tokens high enough.

If this value is too low, the GPU might not reach its full compute capacity because it won't receive enough tokens to process in parallel during prefill.

### 7. vLLM Configuration Example

The following command configures the maximum number of batched tokens and the maximum batch size:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128
```


###

## 8. Batching with Prefill and Decode Together

In LLM serving, requests have varying input and output lengths and can arrive at different points in time.

This creates a scheduling challenge: **What happens when one request is in the decode phase while another incoming request needs to start prefill?**

### Chunked Prefill

This problem can be addressed using **chunked prefill**, where a long input prompt is divided into smaller chunks.

<img width="374" height="159" alt="image" src="https://github.com/user-attachments/assets/f46c1fdf-018d-46d4-ad87-8891bbfb5362" />

For example:

- Request 1 continues its decode step.
- Requests 2 and 3 join the batched iteration and start their own smaller, chunked prefill steps.
- Later, request 2 transitions to decode because it has a shorter prefill than request 3.

### Benefits of Chunked Prefill

- Decode requests no longer have to wait for a long prefill to finish.
- Improves **Inter-Token Latency (ITL)**.
- Throughput usually improves because chunked prefill fills gaps of idle time and makes better use of the GPU.

### Cons of Chunked Prefill

- It improves ITL at the cost of prefill performance because it adds more workload during prefill, making **Time to First Token (TTFT)** longer.
- It does not necessarily improve end-to-end latency. In fact, it usually has some negative effects due to the overhead of computing multiple smaller prefill steps.

Therefore, chunked prefill involves a trade-off that should be considered based on the use case and SLA requirements.

### Parameter to Tune

Another parameter to tune is the size of each prefill chunk.

In other words, we need to determine how many tokens each smaller prefill job should handle.

## 9. Prefill–Decode Disaggregation

An even more advanced technique is **prefill–decode disaggregation**.

It completely separates prefill and decode jobs onto different GPUs and even different nodes.
