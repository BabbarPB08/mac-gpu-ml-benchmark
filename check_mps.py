#!/usr/bin/env python3
"""
Check if MPS (Metal Performance Shaders) is available on this Mac
"""

import sys

def check_pytorch_mps():
    """Check PyTorch MPS support"""
    print("=" * 60)
    print("Checking PyTorch MPS Support")
    print("=" * 60)

    try:
        import torch
        print(f"✓ PyTorch installed: {torch.__version__}")

        if torch.backends.mps.is_built():
            print("✓ PyTorch built with MPS support")

            if torch.backends.mps.is_available():
                print("✓ MPS device is available!")

                # Test basic operation
                try:
                    x = torch.ones(1, device="mps")
                    print("✓ MPS tensor creation successful")
                    print("\n✅ PyTorch MPS is ready to use!")
                    return True
                except Exception as e:
                    print(f"✗ MPS tensor creation failed: {e}")
                    return False
            else:
                print("✗ MPS device not available (macOS 12.3+ required)")
                return False
        else:
            print("✗ PyTorch not built with MPS support")
            print("  Install PyTorch 2.0+: pip install torch torchvision")
            return False

    except ImportError:
        print("✗ PyTorch not installed")
        print("  Install: pip install torch torchvision")
        return False


def check_tensorflow_metal():
    """Check TensorFlow Metal support"""
    print("\n" + "=" * 60)
    print("Checking TensorFlow Metal Support")
    print("=" * 60)

    try:
        import tensorflow as tf
        print(f"✓ TensorFlow installed: {tf.__version__}")

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ GPU devices found: {len(gpus)}")
            for gpu in gpus:
                print(f"  - {gpu.name}")
            print("\n✅ TensorFlow Metal is ready to use!")
            return True
        else:
            print("✗ No GPU devices found")
            print("  Install tensorflow-metal: pip install tensorflow-metal")
            return False

    except ImportError:
        print("✗ TensorFlow not installed")
        print("  Install: pip install tensorflow tensorflow-metal")
        return False


def check_system_info():
    """Display system information"""
    print("\n" + "=" * 60)
    print("System Information")
    print("=" * 60)

    import platform
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Python: {sys.version.split()[0]}")

    # Check if Apple Silicon
    if platform.processor() == 'arm':
        print("✓ Apple Silicon detected (M1/M2/M3)")
    else:
        print("⚠ Not Apple Silicon - MPS may not be available")


def main():
    check_system_info()

    pytorch_ok = check_pytorch_mps()
    tensorflow_ok = check_tensorflow_metal()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    if pytorch_ok:
        print("✅ PyTorch MPS: Ready")
    else:
        print("❌ PyTorch MPS: Not available")

    if tensorflow_ok:
        print("✅ TensorFlow Metal: Ready")
    else:
        print("❌ TensorFlow Metal: Not available")

    print("\nNext Steps:")
    if pytorch_ok:
        print("  Run: python benchmark_pytorch.py --device mps")
    if tensorflow_ok:
        print("  Run: python benchmark_tensorflow.py --device gpu")


if __name__ == '__main__':
    main()
