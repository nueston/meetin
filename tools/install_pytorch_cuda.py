"""
Manual PyTorch CUDA Installation Script
Downloads and installs PyTorch with CUDA support manually
"""

import os
import urllib.request
import subprocess
import sys

def download_file(url, filename):
    """Download a file with progress indicator"""
    print(f"Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"✅ Downloaded {filename}")
        return True
    except Exception as e:
        print(f"❌ Failed to download {filename}: {e}")
        return False

def install_wheel(wheel_path, pip_path):
    """Install a wheel file using pip"""
    print(f"Installing {os.path.basename(wheel_path)}...")
    try:
        result = subprocess.run([pip_path, "install", wheel_path], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Installed {os.path.basename(wheel_path)}")
            return True
        else:
            print(f"❌ Failed to install {os.path.basename(wheel_path)}: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ Error installing {os.path.basename(wheel_path)}: {e}")
        return False

def main():
    # Configuration
    pip_path = "C:/Users/fy37bby/user/dev/learning/meetin/meetin/Scripts/pip.exe"
    download_dir = "pytorch_wheels"
    
    # Create download directory
    os.makedirs(download_dir, exist_ok=True)
    
    # PyTorch wheel files for Windows, Python 3.10, CUDA 11.8
    wheels = [
        {
            "name": "torch",
            "url": "https://download.pytorch.org/whl/cu118/torch-2.1.0%2Bcu118-cp310-cp310-win_amd64.whl",
            "filename": "torch-2.1.0+cu118-cp310-cp310-win_amd64.whl"
        },
        {
            "name": "torchvision", 
            "url": "https://download.pytorch.org/whl/cu118/torchvision-0.16.0%2Bcu118-cp310-cp310-win_amd64.whl",
            "filename": "torchvision-0.16.0+cu118-cp310-cp310-win_amd64.whl"
        },
        {
            "name": "torchaudio",
            "url": "https://download.pytorch.org/whl/cu118/torchaudio-2.1.0%2Bcu118-cp310-cp310-win_amd64.whl", 
            "filename": "torchaudio-2.1.0+cu118-cp310-cp310-win_amd64.whl"
        }
    ]
    
    print("=== Manual PyTorch CUDA Installation ===\n")
    
    # Step 1: Download all wheels
    print("Step 1: Downloading wheel files...")
    downloaded_files = []
    
    for wheel in wheels:
        filepath = os.path.join(download_dir, wheel["filename"])
        
        # Skip if already downloaded
        if os.path.exists(filepath):
            print(f"✅ {wheel['filename']} already exists")
            downloaded_files.append(filepath)
            continue
            
        if download_file(wheel["url"], filepath):
            downloaded_files.append(filepath)
        else:
            print(f"\n❌ Failed to download {wheel['name']}. Try downloading manually:")
            print(f"   URL: {wheel['url']}")
            print(f"   Save as: {wheel['filename']}")
            return
    
    # Step 2: Install wheels
    print(f"\nStep 2: Installing {len(downloaded_files)} wheel files...")
    
    success_count = 0
    for filepath in downloaded_files:
        if install_wheel(filepath, pip_path):
            success_count += 1
    
    # Step 3: Verify installation
    print(f"\nStep 3: Verification...")
    if success_count == len(wheels):
        print("✅ All PyTorch components installed successfully!")
        print("\nTesting CUDA availability...")
        
        try:
            import torch
            print(f"PyTorch version: {torch.__version__}")
            print(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"CUDA version: {torch.version.cuda}")
                print(f"GPU device: {torch.cuda.get_device_name(0)}")
                print("\n🎉 GPU acceleration is ready for Whisper!")
            else:
                print("\n⚠️  PyTorch installed but CUDA not available. Check drivers.")
        except ImportError as e:
            print(f"❌ Import error: {e}")
    else:
        print(f"❌ Only {success_count}/{len(wheels)} components installed successfully")

if __name__ == "__main__":
    main()