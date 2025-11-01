"""
GPU Detection Diagnostic Script
Run this to check your CUDA/GPU setup
"""

def check_gpu_setup():
    print("=== GPU Detection Diagnostic ===\n")
    
    # 1. Check if torch is installed
    try:
        import torch
        print("✅ PyTorch is installed")
        print(f"   PyTorch version: {torch.__version__}")
    except ImportError:
        print("❌ PyTorch is not installed")
        return
    
    # 2. Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"   CUDA available: {cuda_available}")
    
    if cuda_available:
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"   GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        print("   No CUDA GPUs detected")
        print(f"   PyTorch built with CUDA: {torch.version.cuda is not None}")
    
    # 3. Check if you have NVIDIA GPU
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("\n✅ NVIDIA GPU detected by nvidia-smi:")
            # Extract GPU info from nvidia-smi
            lines = result.stdout.split('\n')
            for line in lines:
                if 'GeForce' in line or 'RTX' in line or 'GTX' in line or 'Quadro' in line:
                    print(f"   {line.strip()}")
        else:
            print("\n❌ nvidia-smi command failed")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("\n❌ nvidia-smi not found - NVIDIA drivers may not be installed")
    
    # 4. Recommendations
    print("\n=== Recommendations ===")
    
    if not cuda_available and torch.version.cuda is None:
        print("🔧 Install PyTorch with CUDA support:")
        print("   pip uninstall torch torchvision torchaudio")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    elif not cuda_available and torch.version.cuda is not None:
        print("🔧 PyTorch has CUDA support but can't find GPU:")
        print("   - Check NVIDIA drivers are installed")
        print("   - Check CUDA toolkit is installed")
        print("   - Restart your computer after driver installation")
    elif cuda_available:
        print("✅ Everything looks good! GPU should work with Whisper")

if __name__ == "__main__":
    check_gpu_setup()