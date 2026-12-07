# GPU Attributes

## 1. GPU Compute Attribute

GPU compute performance is usually measured in **TFLOPS (Tera Floating-Point Operations Per Second)**.

FLOPS (Floating-Point Operations Per Second) measures a chip's theoretical GPU compute capability. It indicates how many floating-point operations, such as addition and multiplication, a GPU can perform in one second.

In other words, it measures how fast the GPU can theoretically perform calculations.

- **Tera** means 1 trillion (1,000,000,000,000).
- 1 TFLOPS = 10¹² floating-point operations per second.

From the comparison table, we can see that the **H100 SXM can perform 1,979 × 10¹² operations per second using FP16 precision**.

### Floating-Point Precision: FP16 and FP8

- **FP16 (Half Precision):** Uses 16 bits to represent a floating-point number.
- **FP8:** Uses 8 bits to represent a floating-point number.

FP16 and FP8 are lower-precision numerical formats used in deep learning models.

Because FP8 uses half the number of bits compared to FP16, computation can be almost twice as fast.

## 2. GPU Memory Attributes

### A. GPU Memory (VRAM)

GPU memory is also called **VRAM**.

It indicates the memory capacity available on the GPU for loading the model.

### B. Memory Bandwidth

Memory bandwidth measures the speed at which data can be transferred for GPU computations.

For example:
- H100 NVL has 94 GB of GPU memory.
- H100 SXM has 80 GB of GPU memory.

The H100 NVL has both more memory capacity and higher memory bandwidth than the H100 SXM.

- H100 NVL: 3.9 TB/s
- H100 SXM: 3.35 TB/s

## 3. GPU Bottlenecks During Inference

GPU inference performance depends on having a balance between memory capacity, memory bandwidth, and compute performance.

### Scenario 1: Insufficient GPU Memory

If the GPU has a small amount of memory, we cannot load the model.

### Scenario 2: High Compute Performance but Low Memory Bandwidth

If a GPU has very high FLOPS but low memory bandwidth, the GPU might not be able to receive data quickly enough.

As a result, the GPU can remain underutilized without processing much data.

### Scenario 3: Low Compute Performance but High Memory Bandwidth

If a GPU has weak compute performance but high memory bandwidth, it can transfer data quickly.

However, it cannot process that data at the same speed because its computational capability is limited.

Table for comparison

<img width="369" height="310" alt="image" src="https://github.com/user-attachments/assets/99ed24f7-f52b-4e5b-99c9-9a5d3a59ca64" />

-------------------------------------------------------------------------------------------

# GPU Interconnect Attributes

## 1. What Are GPU Interconnects?

GPU interconnects enable high-speed data transfer between multiple GPUs, both within a single node and across multiple nodes.

With the emergence of increasingly larger models, a single GPU is no longer powerful enough to host many models.

There are two situations where multiple GPUs may be required:

1. **Serving large models:** A very large model may require multiple GPUs, with each GPU loading a portion of the model weights or layers.

2. **Latency-sensitive use cases:** If a single GPU cannot meet the required latency, multiple GPUs may need to work together to achieve faster inference speeds.

In these situations, GPU interconnect specifications become critical.

<img width="371" height="73" alt="image" src="https://github.com/user-attachments/assets/e751beae-a88d-46cd-8fc8-c036782118ee" />

## 2. GPU Form Factor

The form factor defines a GPU's:
- Physical size.
- Power requirements.
- Cooling design.

These characteristics determine how the GPU integrates into a server or workstation.

There are two common GPU form factors:

### A. SXM

SXM GPUs are mounted directly onto the motherboard through a custom socket.

### B. PCIe

PCIe stands for **Peripheral Component Interconnect Express**.

PCIe GPUs are inserted into a PCIe slot.

PCIe is a commonly used standard for data transfer between various electronic components.

A PCIe version of a GPU is generally:
- More widely compatible.
- Cheaper.
- Less performant compared to the corresponding SXM version.

SXM GPUs allow faster connections, better power delivery, and enhanced cooling to achieve better performance.

## 3. NVLink

**NVLink** is NVIDIA's high-speed interconnect technology that enables direct GPU-to-GPU communication for faster, high-bandwidth data transfer.

For GPU variants without NVLink, GPU-to-GPU communication falls back to PCIe, which is significantly slower.

### NVLink Bridge

One drawback of the NVLink Bridge setup is that it can connect only two GPUs, as shown in the figure below.


With the SXM version, up to eight GPUs within the same node can be connected with NVLink,like 

<img width="353" height="127" alt="image" src="https://github.com/user-attachments/assets/45ef66be-0045-473d-b455-e2ba95a6ecb6" />

### B. NVLink with SXM

With the SXM version, up to eight GPUs within the same node can be connected using NVLink.

Since SXM can connect eight GPUs, and each GPU has an interconnect bandwidth of 900 GB/s, each GPU must split its total bandwidth across seven dedicated point-to-point connections.

- Total bandwidth per GPU: 900 GB/s.
- Number of connections: 7.
- Bandwidth per connection: Approximately 128 GB/s.

Calculation:

900 GB/s ÷ 7 = approximately 128 GB/s per connection.

Each connection links one GPU to another GPU in the system.


## 4. NVSwitch

**NVSwitch** is a separate, expensive, high-bandwidth switch that connects multiple NVLink-enabled GPUs together.

We can use NVSwitches to achieve the full 900 GB/s bandwidth across all GPU connections.

<img width="353" height="179" alt="image" src="https://github.com/user-attachments/assets/48eeaa31-539f-4c2d-bfd3-1c7fb9351ecd" />

Although using an NVSwitch greatly increases interconnect bandwidth, it is the most expensive of all the setups.

It can also be overkill if the workload does not require that much GPU-to-GPU communication.


# GPU Interconnects Across Multiple Nodes and GPU Power Consumption

## 1. Inter-Node Interconnects

The maximum number of GPUs within a single node is usually capped at eight due to:
- Physical constraints.
- Power supply requirements.
- Cooling concerns.
- Software support.

As Large Language Models (LLMs) continue to grow, even eight GPUs within a single node may become insufficient.

In such situations, **inter-node interconnects** become important, especially when serving models across multiple nodes.

### InfiniBand (IB) with GPUDirect RDMA

One of the best solutions for inter-node communication is using **InfiniBand (IB) with GPUDirect RDMA**.

RDMA stands for **Remote Direct Memory Access**.

It enables direct memory access between GPUs across different nodes.

<img width="385" height="151" alt="image" src="https://github.com/user-attachments/assets/69ce7e30-0cad-4a3d-9b15-2d74210be205" />


## 2. GPU Power Consumption

GPU power consumption is a hidden but fundamental GPU metric.

GPU power is typically measured in **watts (W)** and is most commonly expressed as **Thermal Design Power (TDP)**.

TDP represents the maximum sustained power the GPU is designed to consume under continuous load.

Modern data centre GPUs have a wide range of power requirements, from a few hundred watts to 700 watts or more per accelerator.

Higher power budgets enable:
- Greater compute density.
- Higher memory bandwidth.

However, higher power consumption also results in stricter requirements for:
- Cooling.
- Power delivery.
- System integration.
