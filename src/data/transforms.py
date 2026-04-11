from __future__ import annotations

from typing import Callable, Dict

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TwoCropTransform:
    def __init__(self, base_transform: Callable):
        self.base_transform = base_transform

    def __call__(self, image):
        return [self.base_transform(image), self.base_transform(image)]


class MultiCropTransform:
    def __init__(self, global_transform: Callable, local_transform: Callable, local_crops: int = 6):
        self.global_transform = global_transform
        self.local_transform = local_transform
        self.local_crops = local_crops

    def __call__(self, image):
        crops = [self.global_transform(image), self.global_transform(image)]
        crops.extend(self.local_transform(image) for _ in range(self.local_crops))
        return crops


def simclr_base_transform(image_size: int = 224) -> Callable:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.RandomAutocontrast(p=1.0)], p=0.2),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.35),
            transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0)),
            transforms.RandomApply([transforms.RandomAffine(degrees=8, translate=(0.05, 0.05))], p=0.25),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.1), ratio=(0.3, 3.3), value='random'),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def dino_transforms(global_size: int = 224, local_size: int = 96, local_crops: int = 6) -> Callable:
    global_aug = transforms.Compose(
        [
            transforms.RandomResizedCrop(global_size, scale=(0.4, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.RandomAutocontrast(p=1.0)], p=0.2),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.30),
            transforms.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.10, scale=(0.02, 0.1), ratio=(0.3, 3.3), value='random'),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    local_aug = transforms.Compose(
        [
            transforms.RandomResizedCrop(local_size, scale=(0.05, 0.4)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.RandomAutocontrast(p=1.0)], p=0.15),
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.05)],
                p=0.7,
            ),
            transforms.RandomGrayscale(p=0.25),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.08, scale=(0.02, 0.08), ratio=(0.3, 3.3), value='random'),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return MultiCropTransform(global_aug, local_aug, local_crops=local_crops)


def eval_transform(image_size: int = 224) -> Callable:
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_transforms(image_size: int = 224) -> Dict[str, Callable]:
    return {
        "simclr": TwoCropTransform(simclr_base_transform(image_size)),
        "dino": dino_transforms(global_size=image_size),
        "eval": eval_transform(image_size),
    }
