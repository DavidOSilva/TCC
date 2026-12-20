import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from pathlib import Path
import torch
from datetime import datetime

class Visualizer:
    _DEFAULT_MODEL_ORDER = [
        "unet-resnet50",
        "unet-resnet101",
        "unet-resnet101-np",
        "unet-resnet152",
        "segformer-b0",
        "segformer-b1",
        "segformer-b1-np",
        "segformer-b2",
        "segformer-mitb0",
        "segformer-mitb1",
        "segformer-mitb1-np",
        "segformer-mitb2",
    ]

    def __init__(self, checkpointPath, style="ggplot"):
        plt.style.use(style)
        self.checkpointPath = Path(checkpointPath)
        self.outputPath = self.checkpointPath / "plots"
        self.outputPath.mkdir(parents=True, exist_ok=True)

    
    @staticmethod
    def _computePerSampleRecallIoU(targets, preparedOutputs, threshold=0.5):
        """Compute Recall and IoU (%) per sample for each model output."""
        metricsByModel = {}
        targetsBin = (targets > 0.5).astype(np.uint8)

        for modelName, output in preparedOutputs:
            outputBin = (output > threshold).astype(np.uint8)
            modelMetrics = []

            for idx in range(targetsBin.shape[0]):
                target = targetsBin[idx]
                pred = outputBin[idx]

                tp = np.logical_and(pred == 1, target == 1).sum()
                fn = np.logical_and(pred == 0, target == 1).sum()
                fp = np.logical_and(pred == 1, target == 0).sum()

                # No positive pixels in Ground Truth: Recall is undefined.
                if tp + fn == 0:
                    recall = np.nan
                else:
                    recall = (tp / (tp + fn)) * 100.0

                # Empty union: IoU is undefined.
                if tp + fp + fn == 0:
                    iou = np.nan
                else:
                    iou = (tp / (tp + fp + fn)) * 100.0

                modelMetrics.append((recall, iou))

            metricsByModel[modelName] = modelMetrics

        return metricsByModel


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

    @staticmethod
    def plotModelComparison(
        images,
        targets,
        modelOutputs,
        rowLabels=None,
        columnLabels=["VH", "VV", "GROUND TRUTH"],
        modelOrder=None,
        perSampleMetrics=None,
        threshold=0.5,
        savePlot=True,
        fileName=None,
        sarRange=(-40, 5),
        outputPath=Path("./")
    ):
        """
        Plota M amostras em linhas e compara VV, VH, Ground Truth e N saidas binarizadas.

        modelOutputs pode ser:
            - dict: {"Modelo A": outputsA, "Modelo B": outputsB}
            - lista de tuplas: [("Modelo A", outputsA), ("Modelo B", outputsB)]
            - tensor/array unico: outputs de um modelo

        modelOrder (opcional): lista com a ordem desejada dos nomes dos modelos.
        Os nomes presentes em modelOutputs e ausentes em modelOrder sao incluidos ao final.

        perSampleMetrics (opcional): dict no formato
        {
            "nome_modelo": [(recall_pct, iou_pct), ...],
            ...
        }
        Se nao for fornecido, Recall/IoU sao calculados automaticamente com base em
        targets e modelOutputs.

        Os outputs devem estar como probabilidades. Caso estejam como logits, aplique
        torch.sigmoid antes de chamar esta funcao.
        """
        if isinstance(images, torch.Tensor): images = images.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor): targets = targets.detach().cpu().numpy()

        images = np.asarray(images)
        targets = np.asarray(targets)

        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets[:, 0]
        elif targets.ndim == 4 and targets.shape[-1] == 1:
            targets = targets[..., 0]

        if isinstance(modelOutputs, dict):
            outputItems = list(modelOutputs.items())

            defaultOrder = Visualizer._DEFAULT_MODEL_ORDER
            order = defaultOrder if modelOrder is None else list(modelOrder)

            # Ordena primeiro pelos nomes conhecidos e mantem os demais ao final.
            orderIndex = {name: idx for idx, name in enumerate(order)}
            outputItems.sort(key=lambda item: (orderIndex.get(item[0], len(orderIndex)), item[0]))
        elif isinstance(modelOutputs, (list, tuple)):
            if len(modelOutputs) == 0:
                raise ValueError("modelOutputs must contain at least one model output.")
            firstItem = modelOutputs[0]
            if isinstance(firstItem, (list, tuple)) and len(firstItem) == 2:
                outputItems = list(modelOutputs)
            else:
                outputItems = [(f"Model {i + 1}", output) for i, output in enumerate(modelOutputs)]
        else:
            outputItems = [("Output", modelOutputs)]

        preparedOutputs = []
        for modelName, output in outputItems:
            if isinstance(output, torch.Tensor):
                output = output.detach().cpu().numpy()
            output = np.asarray(output)
            if output.ndim == 4 and output.shape[1] == 1:
                output = output[:, 0]
            elif output.ndim == 4 and output.shape[-1] == 1:
                output = output[..., 0]
            preparedOutputs.append((modelName, output))

        if perSampleMetrics is None:
            perSampleMetrics = Visualizer._computePerSampleRecallIoU(
                targets=targets,
                preparedOutputs=preparedOutputs,
                threshold=threshold,
            )

        numRows = images.shape[0]
        numModels = len(preparedOutputs)
        numCols = 3 + numModels

        if images.ndim != 4 or images.shape[1] < 2:
            raise ValueError("images must have shape [M, C, H, W] with at least 2 SAR channels.")
        if targets.shape[0] != numRows:
            raise ValueError("targets must have the same number of samples as images.")
        for modelName, output in preparedOutputs:
            if output.shape[0] != numRows:
                raise ValueError(f"Output '{modelName}' must have the same number of samples as images.")

        figWidth = max(12, numCols * 3.2)
        figHeight = max(3.2, numRows * 3.0)
        fig, axes = plt.subplots(numRows, numCols, figsize=(figWidth, figHeight), squeeze=False)

        colTitles = [columnLabels[0], columnLabels[1], columnLabels[2]] + [
            f"{modelName.upper()}" for modelName, _ in preparedOutputs
        ]

        sarMin, sarMax = sarRange
        imSar = None

        for row in range(numRows):
            rowData = [images[row, 0], images[row, 1], targets[row]]
            rowData.extend([(output[row] > threshold).astype(np.float32) for _, output in preparedOutputs])

            for col in range(numCols):
                ax = axes[row, col]

                if col < 2:
                    im = ax.imshow(rowData[col], cmap="gray", vmin=sarMin, vmax=sarMax)
                    if imSar is None: imSar = im
                else:
                    ax.imshow(rowData[col], cmap="gray", vmin=0, vmax=1)

                    if col >= 3:
                        modelName = preparedOutputs[col - 3][0]
                        modelMetrics = perSampleMetrics.get(modelName, [])

                        if row < len(modelMetrics):
                            recall, iou = modelMetrics[row]

                            recallText = "N/A" if np.isnan(recall) else f"{recall:.1f}%"
                            iouText = "N/A" if np.isnan(iou) else f"{iou:.1f}%"

                            ax.set_xlabel(
                                f"Recall: {recallText}\nIoU: {iouText}", fontsize=14, labelpad=7, fontweight="bold"
                            )

                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(colTitles[col], fontweight="bold", fontsize=14, pad=10)
                if col == 0 and rowLabels is not None:
                    ax.set_ylabel(str(rowLabels[row]), fontweight="bold", fontsize=10, rotation=0, labelpad=36, va="center")

        fig.subplots_adjust(hspace=0.3, wspace=0.08, bottom=0.08)

        # if imSar is not None:
        #     cbarAx = fig.add_axes([0.25, 0.025, 0.5, 0.015])
        #     cbar = fig.colorbar(imSar, cax=cbarAx, orientation="horizontal")
        #     cbar.set_label("SAR Data Intensity (dB)", fontweight="bold", fontsize=10, labelpad=2)

        if savePlot:
            outputPath.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
            if fileName is None:
                fileName = f"modelComparison-{timestamp}.png"
            plt.savefig(outputPath / fileName, dpi=300, bbox_inches="tight")
            print(f"📊 Model comparison plot saved to {outputPath / fileName}")

        plt.show()
        return fig, axes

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
