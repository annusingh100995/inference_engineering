# Arithmetic Intensity

## 1. What Is Arithmetic Intensity?

Arithmetic intensity is the ratio of the number of operations performed by an algorithm to the amount of data accessed.

It measures how much computation is performed relative to the amount of data moved to the compute unit.

**Formula:**

```text
Arithmetic Intensity = Number of FLOPS / Data Movement (Bytes)
```

It is expressed in **FLOPS per byte (FLOPS/B)**.

### Understanding Arithmetic Intensity

- **Low computation + High data reading and writing = Low Arithmetic Intensity**
- **High computation + Low data reading and writing = High Arithmetic Intensity**

In other words:

- Low arithmetic intensity means more data movement relative to the amount of computation.
- High arithmetic intensity means more computation relative to the amount of data movement.

## 2. Understanding Data Movement in GPU

Data movement should not be confused with model loading.

- **Model loading:** Happens before inference, when model weights are loaded into GPU memory.
- **Data movement during inference:** Happens during model execution, when model weights and intermediate outputs are transferred between different levels of GPU memory for computation.

During inference, the model weights are already stored in GPU memory, specifically in **HBM (High Bandwidth Memory)**.

HBM is a special type of DRAM (Dynamic Random Access Memory).

### GPU Memory Hierarchy

GPUs have different types of memory:

**A. HBM (High Bandwidth Memory)**

- Located off-chip.
- Used to store large amounts of data, such as model weights.
- Has higher capacity but is slower than on-chip SRAM.

**B. SRAM (Static Random Access Memory)**

On-chip memory includes:

- L2 cache.
- L1 cache.
- Shared memory.

SRAM is smaller and more expensive than HBM, but significantly faster. It is located close to the compute units.

In other words:

- **SRAM trades capacity and cost for speed.**
- **HBM trades speed for capacity.**

GPUs use SRAM to support low-latency computation and HBM to store large amounts of data, such as model weights.

## 3. How Data Moves During GPU Computation

During model serving, model weights are moved from GPU memory (HBM), through SRAM, and eventually into registers, where the actual computation takes place.

The model weights stored in GPU memory are continuously read during inference, along with intermediate outputs, and moved into registers for computation.

Since HBM is the slowest among these memory levels, GPU memory bandwidth is the number we should use to estimate data movement to the compute units.

<img width="328" height="85" alt="image" src="https://github.com/user-attachments/assets/f16ca1c5-9f6e-4220-a5c5-7f244fb1c5bb" />


## 4. Calculating Theoretical Arithmetic Intensity of a GPU

By looking at GPU specifications, such as the L40S GPU specifications in Table, we can calculate the chip's theoretical arithmetic intensity.

<img width="247" height="179" alt="image" src="https://github.com/user-attachments/assets/fd3b8f2d-b649-44e6-9f40-fc37d7dd5d55" />

For half precision (FP16 Tensor Core), the L40S has:

- Compute performance: 362 TFLOPS.
- Memory bandwidth: 864 GB/s.

**Formula:**

```text
Arithmetic Intensity = FLOPS / Memory Bandwidth
```

**Calculation:**

```text
= 362 TFLOPS / 864 GB/s

= (362 × 10¹² FLOPS) / (864 × 10⁹ Bytes)

≈ 419 FLOPS/Byte
```

Therefore, the theoretical arithmetic intensity of the L40S GPU for FP16 Tensor Core operations is approximately **419 FLOPS per byte**.

## 5. Roofline Model

Now that we have calculated arithmetic intensity, we can draw a **Roofline Model**.

<img width="361" height="155" alt="image" src="https://github.com/user-attachments/assets/e511285c-47dc-437d-a12c-c70eefede307" />


The Roofline Model is a visual performance model that relates a system's compute capability and memory bandwidth.

It helps identify whether an application is:

- **Compute-bound:** Limited by the GPU's computational capability.
- **Memory-bound:** Limited by the GPU's memory bandwidth.

Data Point 1: Memory-Bound

Arithmetic intensity: 219 FLOPS/Byte.

This point is bound by memory bandwidth because the GPU cannot utilize all the compute performance available.

The GPU has additional compute capacity, but it cannot perform more calculations because data movement is the bottleneck.

Data Point 2: Compute-Bound

Arithmetic intensity: 1,000 FLOPS/Byte.

This point is considered compute-bound because it has already reached the maximum compute performance available.

No matter how much more data the GPU can read, it cannot perform calculations faster because it has reached its maximum computational capacity.

Key takeaway:

Data Point 1: Limited by how quickly data can be transferred.

Data Point 2: Limited by how quickly calculations can be performed.

---------------------------------------------------------------------------

## Arithmetic Intensity During Prefill and Decode

### 1. Mapping Matrix Dimensions to LLM Serving

In generic matrix multiplication, we use the variables **M, N, and K**. For LLM serving, these variables are replaced with **s and h** to represent the actual matrix dimensions.

- **h:** The weight (or hidden) dimension. It does not change between prefill and decode.
- **s:** The sequence length.

The matrix dimensions differ between prefill and decode:

**Prefill:**

- All input tokens are processed together.
- Therefore, the matrix has a large number of rows, represented by `s`.
- `s` corresponds to the input sequence length.

**Decode:**

- Tokens are generated one at a time.
- Therefore, `s_decode`, which represents the sequence length during decode, is always **1**.

### 2. Arithmetic Intensity Formula

The arithmetic intensity formula for generic matrix multiplication is:

```
Arithmetic Intensity = (M × N × K) / (M × K + K × N + M × N)
```

Replacing the variables with the dimensions used in LLM serving:

```
Arithmetic Intensity = (s × h × h) / (s × h + h × h + h × h)
```

### 3. Comparing Prefill and Decode Arithmetic Intensity

Using the formula, we can calculate the arithmetic intensity for different sequence lengths.

| Sequence length (s) | Hidden dimension (h) | Prefill arithmetic intensity (FLOPS/B) | Decode arithmetic intensity (FLOPS/B) | Verdict based on L40S                                         |
| ------------------- | -------------------- | -------------------------------------- | ------------------------------------- | ------------------------------------------------------------- |
| 64                  | 4096                 | 31                                     | 0.5                                   | Memory bandwidth-bound for both prefill and decode            |
| 512                 | 4096                 | 240                                    | 0.5                                   | Memory bandwidth-bound for both prefill and decode            |
| 4096                | 4096                 | 1365                                   | 0.5                                   | Compute-bound on prefill but memory bandwidth-bound on decode |

### 4. Understanding the Results

From the prefill and decode calculations, we can see that:

- **Prefill:** As the sequence length increases, arithmetic intensity increases. When the sequence length is high enough, prefill can saturate GPU compute, making it compute-bound.
- **Decode:** Regardless of how long the sequence is, decode has very low arithmetic intensity. This makes decode memory bandwidth-bound.
