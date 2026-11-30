import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path

def prepare_pair(image_path, mask_path, image_size=256):

    image_path = Path(str(image_path).replace("\\", "/"))
    mask_path = Path(str(mask_path).replace("\\", "/"))
    with Image.open(image_path) as source:
        image = source.resize((image_size, image_size), Image.Resampling.BILINEAR)

    with Image.open(mask_path) as source:
        mask = source.resize((image_size, image_size), Image.Resampling.NEAREST)

    image = np.array(image, dtype=np.float32) / 255
    image = image.transpose(2, 0, 1)

    labels = np.array(mask, dtype=np.int64)
    mask = labels - 1
    mask[labels == 0] = 255

    return image, mask


class LandCoverDataset(Dataset):
    def __init__(self, pairs, image_size=256):
        self.pairs = pairs
        self.image_size=image_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs.iloc[index]
        image, mask = prepare_pair(pair["image"], pair["mask"], self.image_size)
        return torch.from_numpy(image), torch.from_numpy(mask)
