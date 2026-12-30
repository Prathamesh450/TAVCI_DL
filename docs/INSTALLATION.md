# Installation and local model setup

## Python application

The supported documented setup is Windows with Python 3.11 and PowerShell. Other operating systems have not been validated in this release.

~~~powershell
Set-Location '<path-to-TAVCI_Submission>'
python --version # use Python 3.11
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements/ui.txt
python -m streamlit run app.py
~~~

For software tests and research training/evaluation, install the development and evaluation groups:

~~~powershell
python -m pip install -r requirements/dev.txt -r requirements/eval.txt
python -m pytest -q
~~~

requirements/eval.txt includes scikit-learn for logistic-regression/ridge baselines and benchmark comparison metrics. DA-CNN and CRN training also require PyTorch, NumPy, Pillow, and the research data described in the phase reports. Install PyTorch separately using the official CPU or CUDA wheel selector; the commands above choose CPU PyTorch. Recorded Phase 28/31 training used CUDA on an NVIDIA RTX 4060 Laptop GPU.

## Recommended simple demonstration: SmolVLM

For the simplest local demonstration, use SmolVLM-Instruct through Transformers. This route does not need a separate llama.cpp server.

~~~powershell
python scripts/download_smolvlm.py
python -m streamlit run app.py
~~~

In Visual Understanding, choose the configured local SmolVLM model. The download script pins HuggingFaceTB/SmolVLM-Instruct to revision bb436dc36521da6d8cf80a8fdeb12e6b2e323f81. Files go into the Hugging Face cache or the directory passed to --cache-dir. The app does not download model weights at startup. Review the model card and terms before use or redistribution.

## Optional Qwen GGUF CPU profile

This advanced route needs two GGUF assets and a strictly identified llama-server.exe. The model files are not bundled. Keep the two GGUF files together under models/gguf/.

The compatible files are published by the official ggml-org/Qwen2.5-VL-3B-Instruct-GGUF repository at revision 5037fcf163dd95d1e41d1974465f0898ed108ca2:

| Required file | Expected size | Required SHA-256 |
|---|---:|---|
| Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf | 1,929,901,056 bytes | d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12 |
| mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf | 844,757,728 bytes | 980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904 |

Install the hf CLI through the project's Hugging Face Hub dependency, create the local directory, and download both files from the pinned repository revision:

~~~powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force .\models\gguf | Out-Null
hf download ggml-org/Qwen2.5-VL-3B-Instruct-GGUF Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf --revision 5037fcf163dd95d1e41d1974465f0898ed108ca2 --local-dir .\models\gguf
Get-FileHash .\models\gguf\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf -Algorithm SHA256
Get-FileHash .\models\gguf\mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf -Algorithm SHA256
~~~

The CPU profile requires llama-server.exe version 1.0.0-dev, build 12387, source commit a956a852c9c8bc1fb07206364838ddef299178c0, with SHA-256 1c7872a83a1dc2db2334734b15a38540e3a0279e16093d4fb0ef37d40939e387. Verify the installed binary before configuring it:

~~~powershell
& 'D:\tools\llama-server.exe' --version
Get-FileHash 'D:\tools\llama-server.exe' -Algorithm SHA256
~~~

The official llama.cpp source commit and build instructions are available at https://github.com/ggml-org/llama.cpp/tree/a956a852c9c8bc1fb07206364838ddef299178c0 and https://github.com/ggml-org/llama.cpp#build. A candidate can be built from that commit on Windows:

~~~powershell
git clone https://github.com/ggml-org/llama.cpp.git
git -C .\llama.cpp checkout a956a852c9c8bc1fb07206364838ddef299178c0
cmake -S .\llama.cpp -B .\llama.cpp\build -DCMAKE_BUILD_TYPE=Release
cmake --build .\llama.cpp\build --config Release --target llama-server --parallel
~~~

Compiler and build settings affect the executable hash. A source build is not guaranteed to match the required SHA. This pass did not identify an official public Windows binary download tied to that exact hash; the app rejects a different executable. If you cannot obtain the exact reviewed binary, use the recommended SmolVLM demonstration path.

Configure the local executable and asset folder in the current PowerShell session:

~~~powershell
$env:EAIC_STANDARD_CPU_LLAMA_SERVER = (Resolve-Path 'D:\tools\llama-server.exe').Path
$env:EAIC_GGUF_DIR = (Resolve-Path '.\models\gguf').Path
python -m streamlit run app.py
~~~

The app starts only a server process it owns and verifies file hashes, executable capabilities, port ownership, and current resource checks before inference.

## Model terms

Model access does not transfer ownership or grant permission to redistribute weights. Check the exact model card and revision before use. See the third-party notices.