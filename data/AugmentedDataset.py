import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
import random

class AugmentedDataset(Dataset):
    def __init__(self, dataset, applyAugmentation=True):
        self.dataset = dataset
        self.applyAugmentation = applyAugmentation

    def _applyAugmentation(self, image, mask):
        # Força 4 dimensões (C, H, W) para as transformações do torchvision
        if image.ndim == 3: image = image.unsqueeze(0)
        elif image.ndim == 2: image = image.unsqueeze(0).unsqueeze(0)
        if mask.ndim == 3: mask = mask.unsqueeze(0)
        elif mask.ndim == 2: mask = mask.unsqueeze(0).unsqueeze(0)
        
        # Flip
        if random.random() > 0.5:
            if random.random() > 0.5: # Horizontal
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            else: # Vertical
                image = TF.vflip(image)
                mask = TF.vflip(mask)

        # Rotações (90, 180, 270)
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
        
        # Força para 3 dimensões (C, H, W)
        image = image.squeeze(0)
        mask = mask.squeeze(0)
            
        return image, mask

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = sample["image"]
        mask = sample["mask"]

        if self.applyAugmentation:
            image, mask = self._applyAugmentation(image, mask)

        return {"image": image, "mask": mask, "label": sample["label"]}

    def __len__(self): return len(self.dataset)