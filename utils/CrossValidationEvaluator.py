import torch
import math
import numpy as np
from pathlib import Path

class CrossValidationEvaluator:
    def __init__(self, checkpointPath):
        self.foldsPath = Path(checkpointPath) / "folds"
        self.foldFiles = sorted(list(self.foldsPath.glob("fold*.pth")))
        self.numFolds = len(self.foldFiles)
        self.foldData = self._loadFolds()
        self.stats = self._setFoldStats()
        self.bestFold = self.getBestFold()

    def _loadFolds(self):
        """
        Carrega os arquivos de checkpoint de cada fold e extrai as informações relevantes (loss, métricas, pesos).
        Retorna um dicionário com a estrutura:
        """
        data = {}
        for file in self.foldFiles:
            foldNum = int("".join(filter(str.isdigit, file.name)))
            checkpoint = torch.load(file, map_location="cpu", weights_only=False)
            if "best" in checkpoint:
                data[foldNum] = checkpoint
        return data

    def _setFoldStats(self):
        stats = {"mean": {}, "std": {}, "list": {}}
        # Inicializa listas para acumular valores
        sampleFold = self.foldData[next(iter(self.foldData))]["best"]
        metricKeys = list(sampleFold["valMetrics"].keys()) + ["loss"]
        
        for k in metricKeys:
            values = []
            for fold in self.foldData.values():
                val = fold["best"]["valLoss"] if k == "loss" else fold["best"]["valMetrics"][k]
                values.append(val)
            
            mean = sum(values) / self.numFolds
            std = math.sqrt(sum((x - mean)**2 for x in values) / self.numFolds)
            
            stats["mean"][k] = mean
            stats["std"][k] = std
            stats["list"][k] = values
        return stats
    
    def getBestFold(
            self,
            # recallWeight=0.55,
            # iouWeight=0.45
    ):
        bestScore = -float("inf")
        bestFoldNum = None
        bestFoldData = None

        for foldNum, data in self.foldData.items():
            valMetrics = data["best"]["valMetrics"]
        
            score = np.power((valMetrics["recall"]**2 * valMetrics["precision"] * valMetrics["iou"]**2), 1/5)
            # score = (recallWeight * valMetrics["recall"]) + (iouWeight * valMetrics["iou"])
            if score > bestScore:
                bestScore = score
                bestFoldNum = foldNum
                bestFoldData = data

        return {
            "fold": bestFoldNum,
            "data": bestFoldData, # Retorna o dicionário completo do checkpoint
            "path": self.foldsPath / f"fold{bestFoldNum}.pth",
        }

    def getSummaryText(self, width=173):
        bestData = self.bestFold["data"]["best"]
        metricKeys = ["loss"] + list(bestData["valMetrics"].keys())

        statsStrs, colWidths = {}, {}
        for k in metricKeys:
            mean, std = self.stats["mean"][k], self.stats["std"][k]
            s = f"{mean:.5f} ± {std:.5f}"
            statsStrs[k] = s
            colWidths[k] = len(s)

        labelWidth = 12
        lines = []

        lines.append("")
        lines.append(f" 📊 CROSS-VALIDATION FINAL RESULTS ({self.numFolds} FOLDS) ".center(width, "="))

        partsAvg = []
        for k in metricKeys:
            header = k.upper()
            partsAvg.append(f"{header} {statsStrs[k]}")
        lines.append(f"{'AVG ± STD:':<{labelWidth}} " + " | ".join(partsAvg))

        partsBest = []
        for k in metricKeys:
            header = k.upper()
            val = bestData["valLoss"] if k == "loss" else bestData["valMetrics"][k]
            valStr = f"{val:.5f}"
            partsBest.append(f"{header} {valStr:>{colWidths[k]}}")
        lines.append(f"BEST F{self.bestFold['fold']}:".ljust(labelWidth) + " " + " | ".join(partsBest))

        return "\n".join(lines)