# import os
# from pathlib import Path
# import torch
# from torch.utils.data import Dataset
# import rasterio
# import warnings
# from rasterio.errors import NotGeoreferencedWarning
# from rasterio.windows import Window

# warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)

# classMap = {
#     "No oil": 0,
#     "Oil": 1,
#     "Lookalike": 2,
# }

# class TrujilloDataset(Dataset):
#     def __init__(self,
#             rootPath,
#             patchSize=2048,
#             stride=2048,
#             transform=None,
#             mean=[-19.745369, -31.290648, -11.545287], # Média e desvio padrão calculados a partir do dataset (VV, VH, VV-VH)
#             std=[6.230693, 7.9236083, 5.5013924]
#         ):
#         """
#         rootPath: path to the dataset directory
#         transform: optional transform applied to image and mask
#         """
#         self.rootPath = Path(rootPath)
#         self.patchSize = patchSize
#         self.stride = stride
#         self.transform = transform
#         self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1) # (C, 1, 1) for broadcasting
#         self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

#         self.samples = []
#         self._buildIndex()

#     def _buildIndex(self):
#         imgRoot = self.rootPath / "Images"
#         maskRoot = self.rootPath / "Mask"

#         for className in classMap.keys():
#             imgDir = imgRoot / className
#             maskDir = maskRoot / className
#             if not imgDir.exists(): continue

#             for imgPath in sorted(imgDir.glob("*.tif")):
#                 stem = imgPath.stem  # Ex: "00001"
#                 maskPath = next(maskDir.glob(f"{stem}*.tif"))
#                 with rasterio.open(imgPath) as src: H, W = src.height, src.width

#                 # self.samples.append(
#                 #     (imgPath, maskPath, classMap[className])
#                 # )

#                 for top in range(0, H - self.patchSize + 1, self.stride):
#                     for left in range(0, W - self.patchSize + 1, self.stride):

#                         window = Window(left, top, self.patchSize, self.patchSize)

#                         self.samples.append({
#                             "imgPath": imgPath,
#                             "maskPath": maskPath,
#                             "window": window,
#                             "label": classMap[className]
#                         })

#     def __len__(self): return len(self.samples)

#     def _loadImage(self, path, window):
#         """
#         Load TIFF with 2 bands (VH, VV) 
#         Output: Tensor (3, H, W)
#         Band 1: VH, Band 2: VV
#         """
#         with rasterio.open(path, sharing=False) as src:
#             img = src.read([1, 2], window=window)  # (C, H, W)
        
#         imgTensor = torch.tensor(img, dtype=torch.float32)
#         vv = imgTensor[0]
#         vh = imgTensor[1]
#         diff = vv - vh
#         img3Channels = torch.stack([vv, vh, diff], dim=0) # -> (3, H, W)

#         # Normalize using dataset mean and std
#         imgTensorNorm = (img3Channels - self.mean) / self.std
#         imgTensorNorm = torch.nan_to_num(imgTensorNorm, nan=0.0) # Replace NaNs with 0 after normalization

#         return imgTensorNorm

#     def _loadMask(self, path, window):
#         """
#         Load segmentation mask
#         Output: Tensor (1, H, W)
#         """
#         with rasterio.open(path, sharing=False) as src:
#             mask = src.read(1, window=window)  # single channel

#         return torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

#     def __getitem__(self, idx):
#         sample = self.samples[idx]

#         image = self._loadImage(sample["imgPath"], sample["window"])
#         mask = self._loadMask(sample["maskPath"], sample["window"])

#         if self.transform:
#             image, mask = self.transform(image, mask)

#         return {
#             "image": image,
#             "mask": mask,
#             "label": sample["label"],
#             "path": str(sample["imgPath"])
#         }


from tqdm import tqdm
from pathlib import Path
import torch
from torch.utils.data import Dataset
import rasterio
from rasterio.windows import Window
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
            rootPaths,
            patchSize=512,
            resamplingSize=512,
            preload=True,
            # mean=[-19.745369, -31.290648, -11.545287], # Média e desvio padrão calculados a partir do dataset (VH, VV, VV-VH)
            # std=[6.230693, 7.9236083, 5.5013924]
            normalize = False,
            mean=[-19.745369, -31.290648],
            std=[6.230693, 7.9236083]
        ):
        self.rootPaths = [Path(p) for p in rootPaths] if isinstance(rootPaths, (list, tuple)) else [Path(rootPaths)]
        self.patchSize = patchSize
        self.resamplingSize = resamplingSize
        self.preload = preload
        self.normalize = normalize
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        self.samples = []
        self.samplesByLabel = {label: [] for label in classMap.values()}
        self._buildIndex()
        
        self.images = []
        self.masks = []
        self.labels = []
        if self.preload: self._preloadData()

    def _buildIndex(self):
        for rootPath in self.rootPaths:
            imgRoot = rootPath / "Images"
            maskRoot = rootPath / "Mask"

            for className, labelIdx in classMap.items():
                imgDir = imgRoot / className
                maskDir = maskRoot / className
                if not imgDir.exists(): continue

                for imgPath in sorted(imgDir.glob("*.tif")):
                    stem = imgPath.stem
                    try:
                        maskPath = next(maskDir.glob(f"{stem}*.tif"))
                        
                        with rasterio.open(imgPath) as src:
                            height = src.height
                            width = src.width
                        
                        # Varre a imagem criando janelas sem sobreposição
                        for y in range(0, height, self.patchSize):
                            for x in range(0, width, self.patchSize):

                                # if y + self.patchSize > height or x + self.patchSize > width: continue # Descarta patches irregulares
                                
                                w = min(self.patchSize, width - x)
                                h = min(self.patchSize, height - y)

                                self.samples.append({
                                    "imgPath": imgPath,
                                    "maskPath": maskPath,
                                    "label": labelIdx,
                                    "window": Window(x, y, w, h)
                                })
                                self.samplesByLabel[labelIdx].append(len(self.samples) - 1)
                                
                    except StopIteration: print(f"⚠️ Máscara não encontrada para {imgPath}")

    def _preloadData(self):
            pbar = tqdm(total=len(self.samples), desc="🚀 Preloading Dataset", unit="img")
            
            self.images = torch.empty((len(self.samples), 2, self.resamplingSize, self.resamplingSize), dtype=torch.float16)
            self.masks = torch.empty((len(self.samples), 1, self.resamplingSize, self.resamplingSize), dtype=torch.uint8)
            self.labels = torch.empty(len(self.samples), dtype=torch.long)

            for i, sample in enumerate(self.samples):
                self.images[i] = self._loadImage(sample["imgPath"], sample["window"])
                # self.images[i] = self._addDifferenceChannel(self.images[i])
                if self.normalize: self.images[i] = self._normalizeImage(self.images[i])
                self.masks[i] = self._loadMask(sample["maskPath"], sample["window"])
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
        diff = img[0:1] - img[1:2] # Diferença (VH - VV)
        img3Ch = torch.cat([img, diff], dim=0)
        return img3Ch.to(torch.float16)
    
    def _loadImage(self, path, window):
        with rasterio.open(path, sharing=False) as src:
            img = src.read(
                [1, 2],
                out_shape=(2, self.resamplingSize, self.resamplingSize), 
                resampling=rasterio.enums.Resampling.bilinear,
                window=window
            )
            img = torch.from_numpy(img).to(torch.float16)
            if img.ndim == 2: img = img.unsqueeze(0) # Garantir 3 dim. (C, H, W)
        return img

    def _loadMask(self, path, window):
        with rasterio.open(path, sharing=False) as src:
            mask = src.read(
                1,
                out_shape=(1, self.resamplingSize, self.resamplingSize),
                resampling=rasterio.enums.Resampling.nearest,
                window=window
            )
            mask = torch.from_numpy(mask).to(torch.uint8)
            if mask.ndim == 2:  mask = mask.unsqueeze(0)
        return mask

    def __getitem__(self, idx):
        if self.preload:
            image = self.images[idx]
            mask = self.masks[idx]
            label = self.labels[idx]
        else:
            sample = self.samples[idx]
            image = self._loadImage(sample["imgPath"], sample["window"])
            # image = self._addDifferenceChannel(image)
            if self.normalize: image = self._normalizeImage(image)
            mask = self._loadMask(sample["maskPath"], sample["window"])
            label = sample["label"]
            
        mask = mask.to(torch.float32)
        image = image.to(torch.float32)

        return {"image": image, "mask": mask, "label": label}