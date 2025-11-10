import torch
import torchvision

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
else:
    print("No CUDA device available - running on CPU")
    import subprocess

def get_gpu_info():
    try:
        output = subprocess.check_output(["nvidia-smi"], universal_newlines=True)
        return output
    except:
        return "No NVIDIA GPU detected"

print(get_gpu_info())