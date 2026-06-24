import time
import torch
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from trainer.BinaryMetrics import BinaryMetrics
from sklearn.metrics import confusion_matrix

class Evaluator():

    def __init__(self, trainedModel, criterion, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = trainedModel.to(self.device)
        self.criterion = criterion
        self.Metrics = BinaryMetrics(applySigmoid=True)

    @staticmethod
    def _formatMetrics(suffix, loss, metrics, duration=None, endTime=None):
        suffix = suffix.ljust(5)
        valueWidth = 7
        
        lossStr = f" LOSS {loss:>{valueWidth}.5f} "
        if metrics:
            metricsParts = []
            for k, v in metrics.items():
                metricsParts.append(f" {k.upper()} {v:>{valueWidth}.5f} ")
            metricsStr = "|".join(metricsParts)
        else:  metricsStr = " NO METRICS "
            
        baseLine = f"{suffix}: {lossStr}|{metricsStr}"

        if duration is not None and endTime is not None:
            durationStr = str(timedelta(seconds=int(duration))).zfill(8)
            baseLine = f"{baseLine} | ⏱️ {durationStr} | 🏁 {endTime}"

        return baseLine
    
    def evaluate(self, loader, suffix="TEST"):
        self.Metrics.reset()
        totalLoss = 0.0
        
        startTime = time.time()
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["mask"].to(self.device, non_blocking=True)
                outputs = self.model(images)
                if isinstance(outputs, tuple): outputs = outputs[0]
                
                loss = self.criterion(outputs, targets)
                totalLoss += loss.item() * images.size(0)
                
                self.Metrics.update(outputs, targets)
                
        duration = time.time() - startTime
        endTimeStr = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        totalSamples = len(loader.dataset)
        avgLoss = totalLoss / totalSamples
        finalMetrics = self.Metrics.compute()
        cm = self.Metrics.getConfusionMatrix()
        line = self._formatMetrics(suffix, avgLoss, finalMetrics, duration, endTimeStr)
        
        return line, cm
    
    def getCustomConfusionMatrix(self, loader, threshold=0.5):
        customCm = np.zeros((3, 2), dtype=int)  # [[No Oil FP, No Oil TN], [Oil TP, Oil FN], [Lookalike FP, Lookalike TN]]
        self.model.eval()
        
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                mask = batch["mask"].to("cpu", non_blocking=True)
                labels = batch["label"] # Tensor contendo as labels globais do batch (0, 1 ou 2)

                outputs = self.model(images)
                if isinstance(outputs, tuple): outputs = outputs[0]
                    
                preds = (torch.sigmoid(outputs) > threshold).int().cpu()

                for i, label in enumerate(labels):
                    labelIdx = label.item()
                    currentPred = preds[i]
                    currentMask = mask[i]

                    if labelIdx == 0:  # No Oil
                        customCm[0, 0] += ((currentPred == 1) & (currentMask == 0)).sum().item()  # No Oil FP
                        customCm[0, 1] += ((currentPred == 0) & (currentMask == 0)).sum().item()  # No Oil TN
                    elif labelIdx == 1:  # Oil
                        customCm[1, 0] += ((currentPred == 1) & (currentMask == 1)).sum().item()  # Oil TP
                        customCm[1, 1] += ((currentPred == 0) & (currentMask == 1)).sum().item()  # Oil FN
                    elif labelIdx == 2:  # Lookalike
                        customCm[2, 0] += ((currentPred == 1) & (currentMask == 0)).sum().item()  # Lookalike FP
                        customCm[2, 1] += ((currentPred == 0) & (currentMask == 0)).sum().item()  # Lookalike TN

        return customCm
    
    def getContextualConfusionMatrices(self, loader, threshold=0.5):
        matrices = {
            "no oil": np.zeros((2, 2), dtype=int),
            "oil": np.zeros((2, 2), dtype=int),
            "lookalike": np.zeros((2, 2), dtype=int)
        }
        
        labelMap = {0: "no oil", 1: "oil", 2: "lookalike"}
        
        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device, non_blocking=True)
                masks = batch["mask"].to("cpu", non_blocking=True)
                labels = batch["label"]

                outputs = self.model(images)
                if isinstance(outputs, tuple): 
                    outputs = outputs[0]
                    
                preds = (torch.sigmoid(outputs) > threshold).int().cpu()

                for i, label in enumerate(labels):
                    context = labelMap[label.item()]
                    
                    # Achata os tensores da imagem atual para vetores 1D (H * W)
                    yTrue = masks[i].numpy().flatten()
                    yPred = preds[i].numpy().flatten()
                    
                    # O parâmetro labels=[1, 0] garante que a ordem de saída seja exatamente [[TP, FN], [FP, TN]]
                    cm = confusion_matrix(yTrue, yPred, labels=[1, 0])
                    matrices[context] += cm

        return matrices
