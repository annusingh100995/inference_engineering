# GPU Loading Process

The first step in efficient LLM serving is to **load the model weights and cache them in GPU memory**.

### 1. Model Loading Process

During the loading process, model weights are first moved into **CPU memory (also called system memory)** and then transferred to GPU memory.

<img width="370" height="55" alt="image" src="https://github.com/user-attachments/assets/cf36e81e-3c95-42a8-b5d9-4e6b06f39cd8" />


### 2. Why Load and Cache Model Weights in GPU Memory?

<img width="260" height="32" alt="image" src="https://github.com/user-attachments/assets/b7da2d38-afe3-4b70-99e8-6ad9f2280ad3" />

Caching model weights in CPU memory or loading them on demand whenever a serving request arrives is not practical.

This is because both hard disks and CPU memory are significantly slower at transferring model weights compared to GPU memory.

As a result, accessing model weights from these storage locations would be too slow for real-time inference.

Clarify GPU Memory RequirementsDistinguish Storage From Memory


## Estimating Model Size

# How Much GPU Memory Does a Large AI Model Require?

When calculating the memory footprint of an AI model, there are two key variables:

1. **Model parameter count:** The total number of parameters in the model.
2. **Data type (precision):** The number of bits required to store each parameter.

## 1. Model Parameter Count

Let's take a Hugging Face model, **Llama-2-7B**, as an example.

Sometimes, the model name itself indicates the number of parameters it contains.

For example:

- Llama-2-7B contains approximately 7 billion parameters.

The model's `config.json` file provides more details about its configuration.

## 2. Data Type (Precision)

Data type, also known as precision, refers to the number of bits required to store a single model parameter.

The number of bits determines how much memory is required to store each parameter.

For example, BF16 (Brain Floating Point 16) uses 16 bits, or 2 bytes, per parameter.

## 3. Calculating the Model Memory Footprint

Llama-2-7B has approximately 7 billion parameters stored in BF16 format.

Therefore:

- Number of parameters: 7 billion.
- Memory required per parameter: 2 bytes.

<img width="168" height="62" alt="image" src="https://github.com/user-attachments/assets/e9a21dfa-11b5-4bb3-b270-cb9755e90f6e" />

**Calculation:**

7 billion parameters × 2 bytes/parameter

\= 14 billion bytes

≈ **14 GB**

Therefore, the model requires approximately 14 GB of GPU memory to store its parameters in BF16 format.

Conversion
- 1 KB = 1,000 bytes
- 1 MB = 1,000,000 bytes
- 1 GB = 1,000,000,000 bytes
