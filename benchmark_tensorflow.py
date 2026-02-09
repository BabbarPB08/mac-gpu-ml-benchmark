#!/usr/bin/env python3
"""
Apple Silicon Metal Benchmark - TensorFlow CIFAR-10
Compares CPU vs Metal GPU training performance
"""

import argparse
import time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_model():
    """Create a simple CNN for CIFAR-10"""
    model = keras.Sequential([
        layers.Conv2D(32, 3, padding='same', activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10)
    ])
    return model


def benchmark_device(device_name, epochs=5, batch_size=128):
    """Run benchmark on specified device"""

    print(f"\nDevice: {device_name}")
    print("-" * 65)

    # Force device selection
    if device_name == 'cpu':
        tf.config.set_visible_devices([], 'GPU')
        print("GPU disabled - using CPU only")
    else:
        # Use GPU (Metal on Mac)
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"GPU devices found: {len(gpus)}")
            for gpu in gpus:
                print(f"  {gpu.name}")
        else:
            print("WARNING: No GPU devices found")
            return None

    # Load data
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # Normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Create model
    model = create_model()
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # Training
    total_start = time.time()

    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.1,
        verbose=1
    )

    total_time = time.time() - total_start
    samples_per_sec = len(x_train) * epochs / total_time

    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Throughput: {samples_per_sec:.1f} samples/sec")

    # Final metrics
    final_loss = history.history['loss'][-1]
    final_accuracy = history.history['accuracy'][-1] * 100

    return {
        'device': device_name,
        'total_time': total_time,
        'throughput': samples_per_sec,
        'final_accuracy': final_accuracy,
        'final_loss': final_loss
    }


def print_header():
    """Print benchmark header"""
    print("=" * 65)
    print("Apple Silicon ML Benchmark - TensorFlow CIFAR-10")
    print("=" * 65)


def print_comparison(cpu_result, gpu_result):
    """Print comparison between CPU and GPU"""
    if cpu_result and gpu_result:
        speedup = cpu_result['total_time'] / gpu_result['total_time']
        print("\n" + "=" * 65)
        print(f"SPEEDUP: {speedup:.1f}x faster with Metal GPU!")
        print(f"CPU Time: {cpu_result['total_time']:.1f}s")
        print(f"GPU Time: {gpu_result['total_time']:.1f}s")
        print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description='TensorFlow Metal Benchmark')
    parser.add_argument('--device', type=str, default='both',
                       choices=['cpu', 'gpu', 'both'],
                       help='Device to benchmark (default: both)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size (default: 128)')

    args = parser.parse_args()

    print_header()

    # Print system info
    print(f"\nTensorFlow Version: {tf.__version__}")
    print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")

    cpu_result = None
    gpu_result = None

    if args.device in ['cpu', 'both']:
        cpu_result = benchmark_device('cpu', args.epochs, args.batch_size)

    if args.device in ['gpu', 'both']:
        gpu_result = benchmark_device('gpu', args.epochs, args.batch_size)

    if args.device == 'both':
        print_comparison(cpu_result, gpu_result)


if __name__ == '__main__':
    main()
