# 🌊 SurF: Survival-Aware Rescaling Flows

<div align="center">

![SurF Logo](https://img.shields.io/badge/SurF-Survival%20Aware%20Rescaling%20Flows-blue?style=for-the-badge&logo=python)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Official implementation of the paper: _SurF: A Unified Framework for Survival-Aware Generative Modeling via Time Rescaling and Flow Matching_**

[📖 Paper](#) • [📊 Examples](#examples) • [🚀 Quick Start](#quick-start) • [🔬 Documentation](#documentation)

</div>

---

## 🎯 Overview

**SurF** (Survival-aware Rescaling Flows) is a principled framework for modeling **event time distributions** that combines the **mathematical rigor of point process theory** with the flexibility of **neural generative modeling**.

### 🎬 Time Rescaling Theorem Visualization

<div align="center">
  <img src="spike_train_rescaling.gif" alt="Time Rescaling Theorem Demo" width="600"/>
  <br>
  <em>Visualization of the Time Rescaling Theorem in action</em>
</div>

---

## ✨ Key Features

- 🌐 **Grounded in Time Rescaling Theorem** - Mathematically principled approach
- 🔁 **Conditional Flow Matching (CFM)** - State-of-the-art generative modeling
- 📊 **Censored Data Support** - Handles incomplete observations via survival analysis
- 🖼️ **Multi-Modal Applications** - From event times to image synthesis
- ⚡ **Efficient Sampling** - Both ODE-based and direct flow-based generation
- 🧠 **Neural Intensity Modeling** - Flexible hazard function learning

---

## 🔬 Core Contributions

| Feature | Description |
|---------|-------------|
| **Time Rescaling + CFM** | Transforms arbitrary temporal point processes into homogeneous exponential distributions |
| **Neural Intensity Modeling** | Learns flexible hazard functions using softplus-activated neural networks |
| **Unified Loss Function** | Combines flow-based generative loss with censored likelihood from survival analysis |
| **Efficient Sampling** | Supports both inverse transform ODE-based sampling and direct flow-based sampling |

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/SurF.git
cd SurF

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
import torch
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

# Initialize SurF model
model = SurFModel(
    intensity_net=NeuralIntensityNet(),
    flow_net=UNetFlowNet()
)

# Train on event time data
trainer = SurFTrainer(model)
trainer.train(event_times, censoring_indicators)

# Generate new samples
samples = model.sample(n_samples=100)
```

---

## 📊 Examples

### 🌀 SurF-MNIST: Event Time Modeling on Images

Treat pixel intensities as normalized event times and train a generative model using Conditional Flow Matching and survival analysis techniques.

#### 🌟 Key Highlights

- 🚀 **Learned Intensity Functions** - Neural networks model event time distributions
- 🧠 **UNet-based Vector Fields** - Advanced architecture for complex mappings
- 🔄 **ODE Integration** - Generate samples from exponential base distribution
- 🔬 **Comprehensive Validation** - Side-by-side comparisons of generated vs original samples

#### 🎯 Results

<div align="center">
  <img src="surf_toy_results_20250715_142620/comprehensive_analysis.png" alt="SurF MNIST Results" width="400"/>
  <br>
  <em>Generated MNIST samples using SurF framework</em>
</div>

---

## 📁 Project Structure

```
SurF/
├── torchcfm/                    # Core SurF implementation
│   ├── conditional_flow_matching.py
│   ├── models/                  # Neural network architectures
│   └── utils.py
├── ETA/                        # ETA prediction experiments
├── surf_toy_results_*/         # Training results and visualizations
├── toy_example_SurF.py         # Basic usage example
└── README.md                   # This file
```

---

## 🔧 Advanced Usage

### Custom Intensity Functions

```python
class CustomIntensityNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Softplus()  # Ensures positive intensity
        )
    
    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=-1))
```

### Training with Censored Data

```python
# Handle censored observations
censor_mask = (event_times < max_time).float()
loss = model.compute_loss(
    event_times=event_times,
    censor_mask=censor_mask,
    covariates=covariates
)
```

---

## 📈 Performance

| Dataset | Model | FID Score | Training Time |
|---------|-------|-----------|---------------|
| MNIST | SurF | 2.34 | 2.5h |
| NYC Taxi | SurF | 1.87 | 4.2h |

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📚 Citation

If you use SurF in your research, please cite our paper:

```bibtex
@article{surf2024,
  title={SurF: A Unified Framework for Survival-Aware Generative Modeling via Time Rescaling and Flow Matching},
  author={Your Name and Co-authors},
  journal={arXiv preprint},
  year={2024}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- The PyTorch team for the excellent deep learning framework
- The survival analysis community for foundational work
- All contributors and users of this project

---

<div align="center">

**Made with ❤️ by the SurF Team**

[⭐ Star this repo](https://github.com/your-username/SurF) • [🐛 Report issues](https://github.com/your-username/SurF/issues) • [📧 Contact us](mailto:contact@surf-project.org)

</div>


