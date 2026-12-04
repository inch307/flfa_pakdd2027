import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms


MEDICAL = {
    "bloodmnist": "BloodMNIST",
    "organcmnist": "OrganCMNIST",
    "organsmnist": "OrganSMNIST",
    "pathmnist": "PathMNIST",
}
DATASETS = ("cifar10", "fmnist", *MEDICAL)


class Images(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = np.asarray(labels).reshape(-1)
        self.transform = transform
        self.channels = 3 if images.ndim == 4 and images.shape[-1] == 3 else 1
        self.classes = len(np.unique(self.labels))

    def __getitem__(self, index):
        image = np.asarray(self.images[index])
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image.squeeze(-1)
        return self.transform(Image.fromarray(image)), int(self.labels[index])

    def __len__(self):
        return len(self.labels)


def load_dataset(name, root):
    root.mkdir(parents=True, exist_ok=True)
    if name == "cifar10":
        make = lambda train: datasets.CIFAR10(root, train=train, download=True)
        mean = [value / 255 for value in (125.3, 123.0, 113.9)]
        std = [value / 255 for value in (63.0, 62.1, 66.7)]
        size = 32
    elif name == "fmnist":
        make = lambda train: datasets.FashionMNIST(root, train=train, download=True)
        mean, std, size = [0.2860], [0.3530], 28
    else:
        import medmnist

        cls = getattr(medmnist, MEDICAL[name])
        make = lambda train: cls(split="train" if train else "test", root=str(root), download=True)
        channels = 3 if name in ("bloodmnist", "pathmnist") else 1
        mean, std, size = [0.5] * channels, [0.5] * channels, 28

    normalize = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    augment = [transforms.RandomCrop(size, padding=4), transforms.RandomHorizontalFlip()]
    train = make(True)
    transform = transforms.Compose(augment + normalize)
    if name in MEDICAL:
        train_set = Images(train.imgs, train.labels, transform)
        train_set[0]
        test = make(False)
        return train_set, Images(test.imgs, test.labels, transforms.Compose(normalize))
    test = make(False)
    return Images(train.data, train.targets, transform), Images(
        test.data, test.targets, transforms.Compose(normalize),
    )


def partition(train, clients, beta, minimum):
    if clients * minimum > len(train):
        raise ValueError("The minimum client size exceeds the available training data.")
    for _ in range(2000):
        groups = [[] for _ in range(clients)]
        for label in range(train.classes):
            indices = np.flatnonzero(train.labels == label)
            np.random.shuffle(indices)
            proportions = np.random.dirichlet(np.repeat(beta, clients))
            proportions *= [len(group) < len(train) / clients for group in groups]
            splits = (np.cumsum(proportions / proportions.sum()) * len(indices)).astype(int)[:-1]
            groups = [
                group + part.tolist()
                for group, part in zip(groups, np.split(indices, splits))
            ]
        if min(map(len, groups)) >= minimum:
            break

    donors = [group for group in groups if len(group) > minimum]
    for group in groups:
        for donor in donors:
            if len(group) >= minimum:
                break
            count = min(minimum - len(group), len(donor) - minimum)
            if count > 0:
                group.extend(donor[-count:])
                del donor[-count:]
    for group in groups:
        np.random.shuffle(group)
    return groups
