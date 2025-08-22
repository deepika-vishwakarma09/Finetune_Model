# Fine-Tuning Llama-2 7B with QLoRA on the Alpaca Dataset

This project demonstrates how to efficiently fine-tune the **NousResearch/Llama-2-7b-chat-hf** model on the **tatsu-lab/alpaca** instruction dataset.  
It uses modern techniques like **4-bit quantization** and **LoRA (Low-Rank Adaptation)**, collectively known as **QLoRA**, to make the process feasible on consumer-grade hardware such as a single Google Colab T4 GPU.  

The goal is to adapt the base Llama-2 model to better follow user instructions in a **question-and-answer** format.

---

## 🚀 Key Features
- **Model:** `NousResearch/Llama-2-7b-chat-hf`
- **Dataset:** `tatsu-lab/alpaca` (52,000 instructions and demonstrations)
- **Fine-Tuning Method:** Parameter-Efficient Fine-Tuning (PEFT) using **LoRA**
- **Memory Optimization:** 4-bit quantization with **NF4 (bitsandbytes)**
- **Frameworks:** Hugging Face `transformers`, `peft`, `accelerate`, `datasets`

---

## ⚙️ Setup and Installation

### 1. Prerequisites
- Python 3.8 or later
- An NVIDIA GPU with **CUDA 11.8** or later (tested on Google Colab T4)

### 2. Installation
Install all the required libraries:

```bash
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate datasets peft bitsandbytes safetensors trl
```

### 3. Hugging Face Authentication

 - You need a Hugging Face account and an access token to download the Llama-2 model.

## 📚 Usage

 - The workflow is divided into two main steps: training the model and then running inference.

### Step 1: Training the Model

 - This script:

 - Loads the base Llama-2 model

 - Quantizes it to 4-bit

 - Applies a LoRA adapter

 - Fine-tunes the adapter on the Alpaca dataset

 - 👉 The output is not a new 7B-parameter model, but a small lightweight adapter file (~20MB).

### Step 2: Running Inference

 - This script:

 - Loads the original 4-bit Llama-2 model

 - Applies your saved adapter on top of it

 - 👉 The combined model can then be used to generate text that follows your fine-tuned instructions.