import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch

class Visualizer:
    def __init__(self, checkpointPath, style="ggplot"):
        plt.style.use(style)
        self.checkpointPath = Path(checkpointPath)
        self.outputPath = self.checkpointPath / "plots"
        self.outputPath.mkdir(parents=True, exist_ok=True)

    def _getHistory(self, foldPath):
        checkpoint = torch.load(foldPath, map_location="cpu")
        bestEpoch = checkpoint['best']['epoch'] + 1
        history = checkpoint.get("history", [])
        return history, bestEpoch

    def plotTrainingCurves(self, foldNumber, savePlot=True):
        """
        Gera um plot com 1 linha e N colunas comparando Treino vs Validação.
        """
        linesAlpha = 1

        # Verifica se o checkpoint da época existe e carrega o histórico
        foldPath = self.checkpointPath / "folds" / f"fold{foldNumber}.pth"
        if not foldPath.exists(): raise FileNotFoundError(f"Checkpoint fold not found at {foldPath}")
        history, bestEpoch = self._getHistory(foldPath)

        figsizePerCol = (18, 8)
        epochs = [h["epoch"] + 1 for h in history]
        
        # Identifica as métricas
        metrics = [k.replace("train", "").lower() for k in history[0].keys() 
                   if k.startswith("train") and "Loss" not in k]
        
        numCols = 1 + len(metrics)
        fig, axes = plt.subplots(1, numCols, figsize=(figsizePerCol[0] * numCols, figsizePerCol[1]))
        if numCols == 1: axes = [axes]

        def addBestEpochLine(ax):
            ax.axvline(x=bestEpoch, color="#9EA09F", linestyle='--', alpha=0.8, label=f'Best epoch ({bestEpoch})', linewidth=2)

        # Loss
        trainLoss = [h["trainLoss"] for h in history]
        valLoss = [h["valLoss"] for h in history]
        
        axes[0].plot(epochs, trainLoss, label="Train", marker='o', markersize=3, alpha=linesAlpha)
        axes[0].plot(epochs, valLoss, label="Validation", marker='o', markersize=3, alpha=linesAlpha)
        addBestEpochLine(axes[0])
        axes[0].set_title("LOSS", fontweight="bold")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, linestyle='--', alpha=0.7)

        # Metrics
        for i, metricName in enumerate(metrics):
            ax = axes[i + 1]
            # Reconstrói a chave exatamente como salva no histórico do Trainer
            trainKey = f"train{metricName.capitalize()}"
            valKey = f"val{metricName.capitalize()}"
            
            trainVals = [h[trainKey] for h in history]
            valVals = [h[valKey] for h in history]
            
            ax.plot(epochs, trainVals, label="Train", marker='s', markersize=3, alpha=linesAlpha)
            ax.plot(epochs, valVals, label="Validation", marker='s', markersize=3, alpha=linesAlpha)
            addBestEpochLine(ax)
            ax.set_title(f"{metricName.upper()}", fontweight="bold")
            ax.set_xlabel("Epochs")
            ax.set_ylabel(metricName.capitalize())
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        
        if savePlot:
            fileName = f"trainingCurvesFold{foldNumber}.png"
            plt.savefig(self.outputPath / fileName, dpi=300)
            print(f"📊 Plot saved to {self.outputPath / fileName}")
            
        plt.show()