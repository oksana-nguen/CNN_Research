import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from config import DATA_ROOT, SEED, BATCH_SIZE, device


def load_datasets():
    transform = transforms.ToTensor()


    train_full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        download=True,
        transform=transform
    )

    print("Train:", len(train_full))
    print("Test:", len(test_dataset))

    train_size=45000
    val_size=5000

    train_dataset, val_dataset = random_split(
        train_full,
        [train_size, val_size],
        generator = torch.Generator().manual_seed(SEED)
    )
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))


    train_loader = create_loader(train_dataset, True)
    val_loader = create_loader(val_dataset)
    test_loader = create_loader(test_dataset)

    return train_loader, val_loader, test_loader, test_dataset, transform


def load_ood_dataset(transform, test_dataset):
    ood_dataset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT,
        train=False,
        download=True,
        transform=transform
    )

    ood_loader = DataLoader(
        ood_dataset,
        batch_size=128,
        shuffle=False
    )

    print("ID images:", len(test_dataset))
    print("OOD images:", len(ood_dataset))
    return ood_dataset, ood_loader

def create_loader(dataset, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )