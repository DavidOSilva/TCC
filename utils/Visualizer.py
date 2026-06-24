import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from pathlib import Path
import torch
from datetime import datetime

class Visualizer:
    def __init__(self, checkpointPath, style="ggplot"):
        plt.style.use(style)
        self.checkpointPath = Path(checkpointPath)
        self.outputPath = self.checkpointPath / "plots"
        self.outputPath.mkdir(parents=True, exist_ok=True)

    def _getHistory(self, foldPath):
        checkpoint = torch.load(foldPath, map_location="cpu", weights_only=False)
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

    def plotPredictions(self, images, targets, outputs, savePlot=True):

        if isinstance(images, torch.Tensor): images = images.cpu().numpy()
        if isinstance(targets, torch.Tensor): targets = targets.cpu().numpy()
        if isinstance(outputs, torch.Tensor): outputs = outputs.cpu().numpy()

        fig = plt.figure(figsize=(24, 13))
        titles = ["VH", "VV", "Output", "Ground Truth", "Output Binary"]
        sarMin, sarMax = -40, 5
        titlePad = 18
        imSar, imProb = None, None

        gs = GridSpec(
            9, 11,
            figure=fig,
            height_ratios=[1, 1, 1, 1, 1, 0.12, 0.08, 0.12, 0.08],
            width_ratios=[1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
        )

        for i in range(5):

            idxLeft = i
            idxRight = i + 5

            vhLeft, vvLeft = images[idxLeft, 0], images[idxLeft, 1]
            gtLeft, outLeft = targets[idxLeft], outputs[idxLeft]
            binLeft = (outLeft > 0.5).astype(np.float32)
            leftChannels = [vhLeft, vvLeft, outLeft, gtLeft, binLeft]

            vhRight, vvRight = images[idxRight, 0], images[idxRight, 1]
            gtRight, outRight = targets[idxRight], outputs[idxRight]
            binRight = (outRight > 0.5).astype(np.float32)
            rightChannels = [vhRight, vvRight, outRight, gtRight, binRight]

            for j in range(5):
                ax = fig.add_subplot(gs[i, j])

                if j in [0, 1]: cmap, vmin, vmax = "gray", sarMin, sarMax
                elif j == 2: cmap, vmin, vmax = "jet", 0, 1
                else: cmap, vmin, vmax = "gray", 0, 1

                im = ax.imshow(leftChannels[j], cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0: ax.set_title(titles[j], fontweight="bold", fontsize=12, pad=titlePad)

                if i == 0 and j == 0: imSar = im
                if i == 0 and j == 2: imProb = im

            for j in range(5):
                ax = fig.add_subplot(gs[i, j + 6])

                if j in [0, 1]: cmap, vmin, vmax = "gray", sarMin, sarMax
                elif j == 2: cmap, vmin, vmax = "jet", 0, 1
                else: cmap, vmin, vmax = "gray", 0, 1

                ax.imshow(rightChannels[j], cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0: ax.set_title(titles[j], fontweight="bold", fontsize=12, pad=titlePad)

        ax_cbar_sar = fig.add_subplot(gs[6, :])
        cbar_sar = fig.colorbar(imSar, cax=ax_cbar_sar, orientation="horizontal")
        cbar_sar.set_label("SAR Data Intensity (dB)", fontweight="bold", fontsize=11, labelpad=2)

        ax_cbar_prob = fig.add_subplot(gs[8, :])
        cbar_prob = fig.colorbar(imProb, cax=ax_cbar_prob, orientation="horizontal")
        cbar_prob.set_label("Probability", fontweight="bold", fontsize=11, labelpad=2)

        fig.subplots_adjust(hspace=0.2, wspace=0.2)
        if savePlot:
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
            fileName = f"testPredictions-{timestamp}.png"
            plt.savefig(self.outputPath / fileName, dpi=300, bbox_inches="tight")
            print(f"📊 Test predictions plot saved to {self.outputPath / fileName}")
        plt.show()

    def plotContextualConfusionMatrices(self, matrices_dict, savePlot=True):
        """
        Plota as três matrizes de confusão convencionais 2x2 lado a lado.
        matrices_dict: dicionário contendo as chaves 'no_oil', 'oil' e 'lookalike'
                    com numpy arrays de formato (2, 2) ordenados como [[TP, FN], [FP, TN]].
        """
        # Cria uma figura horizontal com 3 subplots (1 linha, 3 colunas)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        greenPastel, redPastel = "#91DDCA", "#FDAEAE"
        
        # Rótulos dos eixos mantendo o padrão do seu projeto
        xLabels = ['Positive\n(Predicted 1)', 'Negative\n(Predicted 0)']
        yLabels = ['Actual 1\n(Target)', 'Actual 0\n(Background)']
        
        # Mapeamento para iterar de forma organizada pelos subplots
        contexts = [
            {"key": "no oil", "title": "No Oil Context", "ax": axes[0]},
            {"key": "oil", "title": "Oil Context", "ax": axes[1]},
            {"key": "lookalike", "title": "Lookalike Context", "ax": axes[2]}
        ]
        
        # Como a matriz agora é 2x2 clássica [ [TP, FN], [FP, TN] ], o padrão de cores e textos é o mesmo para as três
        colorMatrix = [
            [greenPastel, redPastel],   # Linha 1 Real: TP (Acerto), FN (Erro)
            [redPastel, greenPastel]    # Linha 0 Real: FP (Erro),   TN (Acerto)
        ]
        labelsText = [
            ['TP', 'FN'],
            ['FP', 'TN']
        ]

        for ctx in contexts:
            ax = ctx["ax"]
            cm = matrices_dict[ctx["key"]]
            
            # Desenha os blocos coloridos da matriz atual
            for row in range(2):
                for col in range(2):
                    color = colorMatrix[row][col]
                    value = cm[row, col]
                    textLabel = labelsText[row][col]
                    
                    rect = plt.Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=color, edgecolor='white', linewidth=4)
                    ax.add_patch(rect)

                    ax.text(col, row, f"{textLabel}\n{value}", ha='center', va='center', color="#24313F", fontsize=11, fontweight='bold')
            
            # Configurações de limites e eixos para o subplot atual
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(1.5, -0.5)
            
            ax.set_xticks([0, 1])
            ax.set_xticklabels(xLabels, fontsize=10, fontweight='bold')
            ax.set_yticks([0, 1])
            ax.set_yticklabels(yLabels, fontsize=10, fontweight='bold')
            
            ax.set_title(ctx["title"], fontsize=13, fontweight='bold', pad=15)
            ax.set_xlabel('Predicted Value', fontsize=11, fontweight='bold', labelpad=8)
            
            # Remove as bordas dos eixos e os ticks para manter o visual limpo
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.tick_params(axis='both', which='both', length=0)

        # Aplica o rótulo do eixo Y apenas no primeiro gráfico para evitar poluição visual acumulada
        axes[0].set_ylabel('Actual Ground Truth', fontsize=12, fontweight='bold', labelpad=10)
        
        plt.tight_layout()
        if savePlot:
            fileName = "Contextual Confusion Matrices.png"
            plt.savefig(self.outputPath / fileName, dpi=300, bbox_inches='tight')
            print(f"📊 Painel de matrizes salvo com sucesso em: {self.outputPath / fileName}")
        plt.show()

