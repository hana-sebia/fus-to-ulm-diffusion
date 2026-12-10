import torch
import torchvision.transforms.functional as F
from torchvision.transforms.functional import InterpolationMode

class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img1, img2):
        if torch.rand(1) < self.p:
            img1 = F.hflip(img1)
            img2 = F.hflip(img2)
        return img1, img2


class RandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img1, img2):
        if torch.rand(1) < self.p:
            img1 = F.vflip(img1)
            img2 = F.vflip(img2)
        return img1, img2


class RandomRotation:
    def __init__(self, degrees):
        self.degrees = degrees

    def __call__(self, img1, img2):
        # même angle pour les deux
        angle = float(torch.empty(1).uniform_(-self.degrees, self.degrees))
        img1 = F.rotate(img1, angle, interpolation=InterpolationMode.BILINEAR)
        img2 = F.rotate(img2, angle, interpolation=InterpolationMode.BILINEAR)
        return img1, img2


class ComposeTransforms:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img1, img2):
        for t in self.transforms:
            img1, img2 = t(img1, img2)
        return img1, img2
