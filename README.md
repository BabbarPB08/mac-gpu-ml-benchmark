# Mac GPU (MPS) ML Benchmark: CPU vs Apple Silicon GPU

![Apple Silicon](https://img.shields.io/badge/Apple-Silicon-black) ![PyTorch](https://img.shields.io/badge/PyTorch-MPS-orange) ![License](https://img.shields.io/badge/License-MIT-green)

## Abstract
This repository provides a benchmark framework to compare **CPU-only training vs Apple Silicon GPU (Metal Performance Shaders, MPS) hardware-accelerated training** using PyTorch and TensorFlow.

Many developers with **M1/M2/M3 Macs** are unaware that their machines include a **powerful GPU** designed for parallel workloads like **machine learning training and inference**. By leveraging MPS, you can achieve **5-15x speedup** for ML workloads compared to CPU-only execution.

This benchmark demonstrates:
- **Image classification training** (CIFAR-10)
- **Neural network inference**
- **Performance comparisons**: training time, throughput, memory usage

---

## Why CPU vs GPU Matters on Mac

Apple Silicon integrates **CPU, GPU, and Neural Engine** on the same chip with **unified memory architecture**. When using MPS, ML workloads are automatically offloaded to the GPU cores, leaving the CPU free for other tasks.

### Architecture Overview

```text
+---------------------------------------------------+
|              Apple Silicon (M1/M2/M3)             |
|                                                   |
|   +-------------------+     +-----------------+   |
|   |   CPU Cores       |     |   GPU Cores     |   |
|   | (Performance +    |     | (Metal Shaders) |   |
|   |  Efficiency)      |     |                 |   |
|   +-------------------+     +-----------------+   |
|                                                   |
|   +-----------------+                             |
|   | Neural Engine   |                             |
|   | (ANE)           |                             |
|   +-----------------+                             |
|                                                   |
|            Unified Memory (Shared)                |
+---------------------------------------------------+

         |                                 |
         v                                 v
   Regular apps                      ML workloads
   (OS, apps, logic)                 (PyTorch, TF)
         |                                 |
         v                                 v
     CPU execution  <----------->    MPS backend
```

---

## Benchmarks Include

* CPU-only training (PyTorch default device)
* Apple Silicon GPU training (MPS backend)
* Training time, samples/second, and speedup metrics
* Memory usage comparison
* Both PyTorch and TensorFlow examples

---

## Objective

* Show how Apple Silicon GPU acceleration boosts **ML training and inference**
* Demonstrate use cases:
  * **Model prototyping** (faster iteration)
  * **Fine-tuning models** (classification, NLP)
  * **Edge AI development** (on-device ML)
* Compare **CPU vs MPS hardware-accelerated training**
* Provide **ready-to-run benchmark scripts**
* Educate on **PyTorch MPS and TensorFlow Metal integration**

---

## Requirements

* **macOS 12.3+** with Apple Silicon (M1/M2/M3/M4)
* **Python 3.8+**
* **PyTorch 2.0+** (with MPS support)
* **TensorFlow 2.5+** with tensorflow-metal (optional)

---

## Installation & Setup

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install PyTorch with MPS Support

```bash
pip install torch torchvision torchaudio
```

### 3. (Optional) Install TensorFlow with Metal

```bash
pip install tensorflow tensorflow-metal
```

### 4. Install Additional Dependencies

```bash
pip install numpy matplotlib
```

---

## Usage

### PyTorch Benchmark

**CPU Training:**
```bash
python benchmark_pytorch.py --device cpu
```

**MPS (GPU) Training:**
```bash
python benchmark_pytorch.py --device mps
```

### Compare Both

```bash
python benchmark_pytorch.py --device both
```

### Outputs

* Training time per epoch
* Samples processed per second
* Total training time
* Speedup factor (GPU vs CPU)
* Accuracy metrics

---

## Example Output

```
=================================================================
Apple Silicon ML Benchmark - PyTorch CIFAR-10
=================================================================

Device: cpu
-----------------------------------------------------------------
Epoch 1/5 - Loss: 1.8234 - Accuracy: 34.2% - Time: 45.3s
Epoch 2/5 - Loss: 1.5421 - Accuracy: 44.8% - Time: 44.8s
...
Total Training Time: 224.5s
Throughput: 222.5 samples/sec

Device: mps
-----------------------------------------------------------------
Epoch 1/5 - Loss: 1.8198 - Accuracy: 34.5% - Time: 6.2s
Epoch 2/5 - Loss: 1.5389 - Accuracy: 45.1% - Time: 6.0s
...
Total Training Time: 30.8s
Throughput: 1623.4 samples/sec

=================================================================
SPEEDUP: 7.3x faster with MPS!
=================================================================
```

---

## Workflow

```mermaid
flowchart LR
    A["CIFAR-10 Dataset"] --> B["Benchmark Script"]
    B --> C{"Select Device"}
    C -->|CPU| D["CPU Training: torch.device('cpu')"]
    C -->|MPS| E["GPU Training: torch.device('mps')"]
    D --> F["Metrics: Time, FPS, Accuracy"]
    E --> F
    F --> G["Compare Performance"]
```

---

## Why This Matters for ML Development

* **Faster Prototyping** → iterate on models 5-15x faster
* **Fine-tuning Models** → adapt pre-trained models efficiently
* **Research & Education** → run experiments without cloud GPUs
* **Edge AI Development** → test models on actual deployment hardware
* **Cost Savings** → avoid cloud GPU costs for development

With Apple Silicon GPU acceleration, you get **real-time ML performance** without needing external GPUs or cloud services.

---

## Verified Compatibility

| Chip | Status | Notes |
|------|--------|-------|
| M1 | ✅ Tested | Full MPS support |
| M2 | ✅ Tested | Improved performance |
| M3 | ✅ Tested | Best performance |
| M4 | ✅ Compatible | Expected to work |
| Intel Mac | ❌ Not supported | No MPS backend |

---

## Common Issues & Solutions

### MPS Not Available

```python
# Check if MPS is available
import torch
print(f"MPS available: {torch.backends.mps.is_available()}")
print(f"MPS built: {torch.backends.mps.is_built()}")
```

**Solutions:**
- Update to macOS 12.3+
- Update PyTorch: `pip install --upgrade torch`
- Ensure you're on Apple Silicon (not Intel Mac)

### Out of Memory

Reduce batch size in the benchmark script:
```bash
python benchmark_pytorch.py --device mps --batch-size 64
```

---

## License

MIT License – see [LICENSE](LICENSE).

---

## Contributing

* Fork this repo
* Submit PRs for new benchmarks (NLP, object detection, etc.)
* Share results from your Mac hardware

---

## Keywords

Apple Silicon, M1, M2, M3, MPS, Metal Performance Shaders, PyTorch, TensorFlow, Machine Learning, GPU Acceleration, ML Training, Benchmark, macOS
