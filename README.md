# SurF: Survival-Aware Rescaling Flows

**Official implementation of the paper: _SurF: A Unified Framework for Survival-Aware Generative Modeling via Time Rescaling and Flow Matching_**

---

## 📌 Overview

SurF (Survival-aware Rescaling Flows) is a principled framework for modeling **event time distributions** that combines the **mathematical rigor of point process theory** with the flexibility of **neural generative modeling**.

- 🌐 Grounded in the **Time Rescaling Theorem**
- 🔁 Integrates **Conditional Flow Matching (CFM)**
- 📊 Handles **censored data** via **survival analysis**
- 🖼️ Applies to **generative tasks**, such as image synthesis where pixel intensities are treated as event times

---

## 🔬 Core Contributions

- **Time Rescaling + CFM**: Transforms arbitrary temporal point processes into homogeneous exponential distributions and learns mappings via flow-matching.
- **Neural Intensity Modeling**: Learns a flexible hazard function using a softplus-activated neural net.
- **Unified Loss**: Combines flow-based generative loss with censored likelihood from survival analysis.
- **Efficient Sampling**: Supports both inverse transform ODE-based sampling and direct flow-based sampling.

---

# 🌀 SurF-MNIST: Survival-Aware Rescaling Flows with UNet for Event Time Modeling

This repository contains the official PyTorch implementation of **SurF**, a Survival-Aware Rescaling Flow framework applied to MNIST. We treat pixel intensities as normalized event times and train a generative model using Conditional Flow Matching and survival analysis techniques.

---

## 🌟 Highlights

- 🚀 Models event times with **learned intensity functions** and **UNet-based vector fields**
- 🧠 Trains using **Conditional Flow Matching (CFM)** and **censored survival loss**
- 🔄 Generates realistic samples via **ODE integration** from exponential base distribution
- 🔬 Validates model via side-by-side comparisons of generated and original MNIST samples

---

## 📁 Project Structure

