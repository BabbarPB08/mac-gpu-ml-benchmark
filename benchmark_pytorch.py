#!/usr/bin/env python3
"""
Apple Silicon MPS Benchmark - PyTorch CIFAR-10
Compares CPU vs MPS (Metal Performance Shaders) GPU training performance
"""

import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SimpleCNN(nn.Module):
    """Simple CNN for CIFAR-10 classification"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    accuracy = 100. * correct / total
    avg_loss = running_loss / len(train_loader)
    return avg_loss, accuracy


def benchmark_device(device_name, epochs=5, batch_size=128):
    """Run benchmark on specified device"""

    # Check device availability
    if device_name == 'mps':
        if not torch.backends.mps.is_available():
            if not torch.backends.mps.is_built():
                print("ERROR: MPS not available - PyTorch not built with MPS")
                return None
            else:
                print("ERROR: MPS not available - macOS version too old (need 12.3+)")
                return None

    device = torch.device(device_name)
    print(f"\nDevice: {device_name}")
    print("-" * 65)

    # Data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("Loading CIFAR-10 dataset...")
    train_dataset = datasets.CIFAR10(root='./data', train=True,
                                     download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=2)

    # Model setup
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    total_start = time.time()
    epoch_times = []

    for epoch in range(epochs):
        epoch_start = time.time()
        loss, accuracy = train_epoch(model, train_loader, criterion, optimizer, device)
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - "
              f"Accuracy: {accuracy:.1f}% - Time: {epoch_time:.1f}s")

    total_time = time.time() - total_start
    samples_per_sec = len(train_dataset) * epochs / total_time

    print(f"\nTotal Training Time: {total_time:.1f}s")
    print(f"Throughput: {samples_per_sec:.1f} samples/sec")
    print(f"Avg Time/Epoch: {sum(epoch_times)/len(epoch_times):.1f}s")

    return {
        'device': device_name,
        'total_time': total_time,
        'throughput': samples_per_sec,
        'final_accuracy': accuracy,
        'final_loss': loss
    }


def print_header():
    """Print benchmark header"""
    print("=" * 65)
    print("Apple Silicon ML Benchmark - PyTorch CIFAR-10")
    print("=" * 65)


def print_comparison(cpu_result, mps_result):
    """Print comparison between CPU and MPS"""
    if cpu_result and mps_result:
        speedup = cpu_result['total_time'] / mps_result['total_time']
        print("\n" + "=" * 65)
        print(f"SPEEDUP: {speedup:.1f}x faster with MPS!")
        print(f"CPU Time: {cpu_result['total_time']:.1f}s")
        print(f"MPS Time: {mps_result['total_time']:.1f}s")
        print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description='PyTorch MPS Benchmark')
    parser.add_argument('--device', type=str, default='both',
                       choices=['cpu', 'mps', 'both'],
                       help='Device to benchmark (default: both)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size (default: 128)')

    args = parser.parse_args()

    print_header()

    # Print system info
    print(f"\nPyTorch Version: {torch.__version__}")
    print(f"MPS Available: {torch.backends.mps.is_available()}")
    print(f"MPS Built: {torch.backends.mps.is_built()}")

    cpu_result = None
    mps_result = None

    if args.device in ['cpu', 'both']:
        cpu_result = benchmark_device('cpu', args.epochs, args.batch_size)

    if args.device in ['mps', 'both']:
        mps_result = benchmark_device('mps', args.epochs, args.batch_size)

    if args.device == 'both':
        print_comparison(cpu_result, mps_result)


if __name__ == '__main__':
    main()
