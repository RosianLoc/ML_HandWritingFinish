import os
import requests
from torchvision import datasets, transforms
import torch

def download_emnist():
    """Tải EMNIST dataset"""
    transform = transforms.Compose([transforms.ToTensor()])
    
    # Tải EMNIST Letters (A-Z)
    train_dataset = datasets.EMNIST(
        root='./data/emnist', 
        split='letters', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = datasets.EMNIST(
        root='./data/emnist', 
        split='letters', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

def download_mnist():
    """Tải MNIST dataset"""
    transform = transforms.Compose([transforms.ToTensor()])
    
    train_dataset = datasets.MNIST(
        root='./data/mnist', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root='./data/mnist', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    print(f"MNIST Train: {len(train_dataset)}")
    print(f"MNIST Test: {len(test_dataset)}")

if __name__ == "__main__":
    print("Downloading datasets...")
    download_mnist()
    download_emnist()
    print("Done!")