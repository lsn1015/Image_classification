# -*- coding: utf-8 -*-
"""
Create Date Time : 2025/11/14 21:23
Create User : sunny
Desc : Utilities for constructing PyTorch Dataset and DataLoader.
"""
import os
import random
from dataclasses import dataclass
from typing import List, Optional

import cv2 as cv
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


@dataclass
class DataAugmentArgs:
    """Configuration class for data augmentation parameters."""
    p_rota: float = 0.3
    rota_angle: float = 20
    rota_scale_lower: float = 0.3
    rota_scale_high: float = 0.5

    p_cut: float = 0.4
    cut_lower: float = 0.7
    cut_upper: float = 1.0

    p_lr_flip: float = 0.5
    p_tb_flip: float = 0.5


def load_datas(dir_path, class_names: Optional[List[str]] = None):
    """
    Loads image data from the directory.

    Data storage hierarchy is expected to be:
        dir_path
            dir_path/c0
                dir_path/c0/img0.png
                dir_path/c0/img1.jpg
                ....
            dir_path/c1
                dir_path/c1/img0.jpg
                dir_path/c1/img1.png
                ....
            dir_path/c2
                ....
            .....
    :return:
    Tuple of (image_paths, image_labels, class_names).
    """
    # 1. Get all classes in the current directory and the corresponding image paths for each class
    if class_names is None:
        class_names = os.listdir(dir_path)
    class_name2id = {cls_name: cls_id for cls_id, cls_name in enumerate(class_names)}

    image_paths, image_labels = [], []
    for cls_name in class_names:
        cls_path = os.path.join(dir_path, cls_name)
        if not os.path.exists(cls_path):
            continue

        # Filter out hidden files like .DS_Store
        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            image_paths.append(img_path)
            image_labels.append(class_name2id[cls_name])

    return image_paths, image_labels, class_names


# noinspection DuplicatedCode
def load_image(img_file):
    # Load the image, converting the image path to an image object
    img = cv.imread(img_file)
    # OpenCV--BGR to RGB--
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    return img


# noinspection DuplicatedCode
def image_augmentation(img, aug_args: DataAugmentArgs):
    h, w, _ = img.shape  # Get original image height and width

    if random.random() < aug_args.p_rota:
        # Rotation + Scale adjustment
        angle = random.uniform(-aug_args.rota_angle, aug_args.rota_angle)
        scale = random.uniform(1.0 - aug_args.rota_scale_lower, 1.0 + aug_args.rota_scale_high)
        m = cv.getRotationMatrix2D(center=(h / 2, w / 2), angle=angle, scale=scale)
        img = cv.warpAffine(img, m, (w, h), borderValue=[0, 0, 0])

    if random.random() < aug_args.p_cut:
        # Random central cropping
        new_h = min(h, int(h * random.uniform(aug_args.cut_lower, aug_args.cut_upper)))
        new_w = min(w, int(w * random.uniform(aug_args.cut_lower, aug_args.cut_upper)))
        start_h = max(0, int(0.5 * h - new_h / 2.0))
        end_h = min(h, start_h + new_h)
        start_w = max(0, int(0.5 * w - new_w / 2.0))
        end_w = min(w, start_w + new_w)
        img = img[start_h:end_h, start_w:end_w]

    if random.random() < aug_args.p_lr_flip:
        # Horizontal flip (left/right)
        img = cv.flip(img, 1)

    if random.random() < aug_args.p_tb_flip:
        # Vertical flip (top/bottom)
        img = cv.flip(img, 0)

    return img


class MyImageDataset(Dataset):
    def __init__(self,
                 image_paths: List[str], image_labels: List[int], target_size,
                 is_augment: bool = False,
                 aug_args: DataAugmentArgs = None
                 ):
        super().__init__()
        assert len(image_labels) == len(image_paths)
        self.image_paths = image_paths
        self.image_labels = image_labels
        self.target_size = target_size

        self.is_augment = is_augment
        self.aug_args = aug_args

    def __getitem__(self, item):
        """
        :param item: Index id
        :return:
        {image tensor: label tensor}
        """
        # Get the image path and label ID corresponding to this item index
        img_path: str = self.image_paths[item]
        img_label: int = self.image_labels[item]

        # Image loading
        img = load_image(img_path)

        # Data augmentation
        if self.is_augment:
            img = image_augmentation(img, self.aug_args)

        # Image resizing (resize to fixed target size for network input)
        img = cv.resize(img, self.target_size)

        # Data transformation and output
        # [H,W,C] --> [C,H,W]
        img = np.transpose(img, axes=(2, 0, 1))
        img = img / 255.0  # [0,255] -> [0,1]
        return {
            "image": torch.tensor(img, dtype=torch.float32),  # [C,H,W] tensor object
            "label": torch.tensor(img_label, dtype=torch.int64)  # A scalar label tensor
        }

    def __len__(self):
        """
        Gets the total number of samples in the current dataset.
        :return:
        """
        return len(self.image_labels)


def build_dataloader(
        data_dir, batch_size, shuffle, target_size=(100, 100), class_names=None,
        is_augment: bool = False, aug_args: DataAugmentArgs = None
):
    image_paths, image_labels, class_names = load_datas(data_dir, class_names)
    ds = MyImageDataset(
        image_paths=image_paths,
        image_labels=image_labels,
        target_size=target_size,
        is_augment=is_augment,
        aug_args=aug_args
    )
    dataloader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    return ds, dataloader, class_names
