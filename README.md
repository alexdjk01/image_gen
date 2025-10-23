# FLUX Schnell Local Runner

This project allows you to generate images using **FLUX.1-schnell** directly from Python without using ComfyUI.  
It has been developed and tested with **Python 3.11.0**.

---

## 1. Requirements

Before running, make sure you have:

- **Python 3.11.0** (64-bit)  
- **pip** (installed automatically with Python)  
- **Git** (optional, for downloading models manually)  
- **Hugging Face** account with access to the gated model **black-forest-labs/FLUX.1-schnell**  
- **NVIDIA GPU** with at least 12 GB VRAM (recommended)  
- **Windows 10/11**, **Linux**, or **macOS**

---

## 2. Create and activate a virtual environment

### Windows (PowerShell)
```
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS
```
python3.11 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install dependencies

If your repository already contains `requirements.txt`, install everything with:

```
pip install -r requirements.txt
```
---

## 4. Authenticate with Hugging Face

1. Go to https://huggingface.co and log in.  
2. Open the model page: https://huggingface.co/black-forest-labs/FLUX.1-schnell  
3. Click **“Agree & Access”** to accept the model license.  
4. Go to **Settings → Access Tokens → New Token** and create a **Read** token.  
5. Copy your token.  

Then, in your terminal:

```
huggingface-cli login
```
Paste your token when prompted.

---

## 5. Download the model

Run this Python command in your activated environment to download the model:

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="black-forest-labs/FLUX.1-schnell",
    local_dir="flux_schnell_model",
    local_dir_use_symlinks=False
)
```

This will create a folder named `flux_schnell_model` containing the model weights and configuration files.

For best performance, store the folder on a **fast NVMe SSD**, not inside OneDrive or cloud-synced locations.

---

## 6. Verify the model files

After download, ensure you have the following structure:

```
flux_schnell_model/
├── model_index.json
├── transformer/
│   ├── config.json
│   ├── diffusion_pytorch_model-00001-of-00003.safetensors
│   ├── diffusion_pytorch_model-00002-of-00003.safetensors
│   ├── diffusion_pytorch_model-00003-of-00003.safetensors
│   └── diffusion_pytorch_model.safetensors.index.json
├── text_encoder/
│   ├── config.json
│   └── model.safetensors
├── text_encoder_2/
│   ├── config.json
│   └── model.safetensors
├── vae/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
├── tokenizer/
│   ├── merges.txt
│   ├── vocab.json
│   ├── special_tokens_map.json
│   └── tokenizer_config.json
└── tokenizer_2/
    ├── spiece.model
    ├── special_tokens_map.json
    └── tokenizer_config.json
```

---

## 7. Run the model

Once setup is complete, simply execute:

```
python run_flux_schnell_local.py
```

This will:
- Load the FLUX.1-schnell model
- Use the prompt and parameters defined inside the script
- Generate an image and save it as `output.png`

You can modify the default prompt or output path directly inside `run_flux_schnell_local.py`.

---

## 8. Typical setup steps

1. Create and activate a virtual environment  
2. Install dependencies  
3. Log in to Hugging Face  
4. Download the model  
5. Run the script

---

## 9. Troubleshooting

**Cannot access gated repo:**  
You must accept the license on the model page and log in using `huggingface-cli login`.

**Slow loading or missing weights:**  
Ensure the model is stored on an NVMe SSD and not synced with OneDrive.

**Out of memory errors:**  
If your GPU runs out of memory, enable CPU offloading in the script:
```
pipe.enable_model_cpu_offload()
```

**Shape mismatch or missing keys:**  
Re-download the model folder using the instructions above to ensure it matches FLUX.1-schnell.

---

## 10. Python version

This project was built and tested using **Python 3.11.0**.  
Other versions (3.10 or 3.12) may work but are not guaranteed.

---

## 11. Repository structure

```
├── run_flux_schnell_local.py        # Main script to run the model
├── requirements.txt                 # Dependencies
└── README.md                        # Setup and usage guide
```

## Safe-flux.py

##  Dependencies

Make sure your **virtual environment (venv)** is activated, then install:

```
# PyTorch with CUDA 12.4 (GPU version)
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio

# Required libraries
pip install diffusers>=0.31.0 transformers>=4.44 accelerate regex requests safetensors pillow sentencepiece protobuf

# (Optional) xFormers – for more memory-efficient attention on GPU
pip install xformers==0.0.27.post1 -f https://download.pytorch.org/whl/cu124
```

Ensure Ollama is running locally (default http://127.0.0.1:11434):
```
ollama serve
ollama pull granite3-guardian
ollama pull llama-guard3
```





