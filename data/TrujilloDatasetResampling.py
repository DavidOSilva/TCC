from tqdm import tqdm
from pathlib import Path
import torch
from torch.utils.data import Dataset
import rasterio
import warnings
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)

classMap = {
    "No oil": 0,
    "Oil": 1,
    "Lookalike": 2,
}

class TrujilloDataset(Dataset):
    def __init__(self,
            rootPath,
            resamplingSize=512,
            preload=True,
            includeDifferenceChannel=False,
            # mean=[-19.745369, -31.290648, -11.545287], # Média e desvio padrão calculados a partir do dataset (VV, VH, VV-VH)
            # std=[6.230693, 7.9236083, 5.5013924]
            mean=[-19.745369, -31.290648],
            std=[6.230693, 7.9236083]
        ):
        self.rootPath = Path(rootPath)
        self.resamplingSize = resamplingSize
        self.preload = preload
        self.includeDifferenceChannel = includeDifferenceChannel
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        self.samples = []
        self._buildIndex()
        
        self.images = []
        self.masks = []
        self.labels = []
        if self.preload: self._preloadData()

    def _buildIndex(self):
        imgRoot = self.rootPath / "Images"
        maskRoot = self.rootPath / "Mask"

        for className, labelIdx in classMap.items():
            imgDir = imgRoot / className
            maskDir = maskRoot / className
            if not imgDir.exists(): continue

            for imgPath in sorted(imgDir.glob("*.tif")):
                stem = imgPath.stem
                try:
                    maskPath = next(maskDir.glob(f"{stem}*.tif"))
                    
                    self.samples.append({
                        "imgPath": imgPath,
                        "maskPath": maskPath,
                        "label": labelIdx
                    })
                except StopIteration:
                    print(f"⚠️ Máscara não encontrada para {imgPath}")

    def _preloadData(self):
            pbar = tqdm(total=len(self.samples), desc="🚀 Preloading Dataset", unit="img")
            
            self.images = torch.empty((len(self.samples), 2, self.resamplingSize, self.resamplingSize), dtype=torch.float16)
            self.masks = torch.empty((len(self.samples), 1, self.resamplingSize, self.resamplingSize), dtype=torch.uint8)
            self.labels = torch.empty(len(self.samples), dtype=torch.long)

            for i, sample in enumerate(self.samples):
                self.images[i] = self._loadImage(sample["imgPath"])
                if self.includeDifferenceChannel: self.images[i] = self._addDifferenceChannel(self.images[i])
                # self.images[i] = self._normalizeImage(self.images[i])
                self.masks[i] = self._loadMask(sample["maskPath"])
                self.labels[i] = sample["label"]
                pbar.update(1) # Atualiza a barra
            
            pbar.close() # Fecha a barra
            print("✅ Dataset carregado com sucesso!")

    def __len__(self): return len(self.samples)
    
    def _normalizeImage(self, img):
        img = img.to(torch.float32)
        imgNorm = (img - self.mean) / self.std
        return imgNorm.to(torch.float16)

    def _addDifferenceChannel(self, img2Ch):
        img = img2Ch.to(torch.float32) # Para precisão
        diff = img[0:1] - img[1:2] # Diferença (VV - VH)
        img3Ch = torch.cat([img, diff], dim=0)
        return img3Ch.to(torch.float16)
    
    def _loadImage(self, path):
        with rasterio.open(path, sharing=False) as src:
            img = src.read(
                [1, 2],
                out_shape=(2, self.resamplingSize, self.resamplingSize), 
                resampling=rasterio.enums.Resampling.bilinear
            )
        return torch.from_numpy(img).to(torch.float16)

    def _loadMask(self, path):
        with rasterio.open(path, sharing=False) as src:
            mask = src.read(
                1,
                out_shape=(1, self.resamplingSize, self.resamplingSize),
                resampling=rasterio.enums.Resampling.nearest
            )
        return torch.from_numpy(mask).to(torch.uint8)

    def __getitem__(self, idx):
        if self.preload:
            image = self.images[idx]
            mask = self.masks[idx]
            label = self.labels[idx]
        else:
            sample = self.samples[idx]
            image = self._loadImage(sample["imgPath"])
            if self.includeDifferenceChannel: image = self._addDifferenceChannel(image)
            # image = self._normalizeImage(image)
            mask = self._loadMask(sample["maskPath"])
            label = sample["label"]
            
        mask = mask.to(torch.float32)
        image = image.to(torch.float32)

        return {"image": image, "mask": mask, "label": label}