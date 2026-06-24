import torchvision.transforms.functional as TF
from torchvision.transforms import RandomCrop
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset
import random

class AugmentedDataset(Dataset):
    def __init__(self, dataset, proba=0.25, applyAugmentation=True):
        self.dataset = dataset
        self.proba = proba
        self.applyAugmentation = applyAugmentation
        self.transforms = [self._flip, self._rotate, self._randomCropResized]

    @staticmethod
    def _flip(image, mask):
        if random.random() > 0.5: return TF.hflip(image), TF.hflip(mask)
        return TF.vflip(image), TF.vflip(mask)
    
    @staticmethod
    def _rotate(image, mask):
        angle = random.choice([90, 180, 270])
        return TF.rotate(image, angle), TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
    
    @staticmethod
    def _randomCropResized(image, mask):
        origH, origW = image.shape[-2], image.shape[-1] # Shape: (1, C, H, W)
        cropH, cropW = int(image.shape[-2] * 0.75), int(image.shape[-1] * 0.75)

        i, j, h, w = RandomCrop.get_params(image, output_size=(cropH, cropW))

        image = TF.crop(image, i, j, h, w)
        mask = TF.crop(mask, i, j, h, w)

        # Redimensiona para o tamanho original
        image = TF.resize(image, [origH, origW]) # default bilinear
        mask = TF.resize(mask, [origH, origW], interpolation=InterpolationMode.NEAREST)

        return image, mask

    def _applyAugmentation(self, image, mask):
        if random.random() > self.proba: return image, mask

        # Força 4 dimensões (C, H, W) para as transformações do torchvision
        if image.ndim == 3: image = image.unsqueeze(0)
        elif image.ndim == 2: image = image.unsqueeze(0).unsqueeze(0)
        if mask.ndim == 3: mask = mask.unsqueeze(0)
        elif mask.ndim == 2: mask = mask.unsqueeze(0).unsqueeze(0)

        chosenTransforms = random.choice(self.transforms)
        image, mask = chosenTransforms(image, mask)
        
        # # Flip
        # if random.random() > self.proba:
        #     if random.random() > 0.5: # Horizontal
        #         image = TF.hflip(image)
        #         mask = TF.hflip(mask)
        #     else: # Vertical
        #         image = TF.vflip(image)
        #         mask = TF.vflip(mask)

        # # Rotações (90, 180, 270)
        # if random.random() > self.proba:
        #     angle = random.choice([90, 180, 270])
        #     image = TF.rotate(image, angle)
        #     mask = TF.rotate(mask, angle)
        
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