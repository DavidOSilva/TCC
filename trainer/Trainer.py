import time
from tqdm import tqdm
from datetime import datetime, timedelta
from pathlib import Path
import torch
import numpy as np
import copy

class Trainer:
    def __init__(
        self,
        model,
        trainLoader,
        valLoader,
        criterion,
        optimizer,
        Metrics,
        scheduler=None,
        earlyStopping=None,
        device="cuda",
        logPath=Path("training.txt"),
        onEpochStart=None
    ):
        self.logPath = Path(logPath)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.onEpochStart = onEpochStart

        self.model = model.to(self.device)
        self.trainLoader = trainLoader
        self.valLoader = valLoader

        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.earlyStopping = earlyStopping

        self.Metrics = Metrics
        
        self.bestScore = -float("inf")
        self.bestStateDict = None
    
    @staticmethod
    def _formatMetrics(suffix, loss, metrics, duration=None, endTime=None):
        suffix = suffix.ljust(5)
        valueWidth = 7
        
        lossStr = f" LOSS {loss:>{valueWidth}.5f} "
        if metrics:
            metricsParts = []
            for k, v in metrics.items():
                k_upper = k.upper()
                metricsParts.append(f" {k_upper} {v:>{valueWidth}.5f} ")
            metricsStr = "|".join(metricsParts)
        else: metricsStr = " NO METRICS "
        baseLine = f"{suffix}: {lossStr}|{metricsStr}"

        if duration is not None and endTime is not None:
            durationStr = str(timedelta(seconds=int(duration))).zfill(8)
            baseLine = f"{baseLine} | ⏱️ {durationStr} | 🏁 {endTime}"

        return baseLine
    
    def _appendLog(self, text):
        with open(self.logPath, "a") as f:
            f.write(text + "\n")
            f.flush()
    
    def _getBestMetricsInHistory(self):
        if not self.bestStateDict: return None, None, None, None

        bestEp = self.bestStateDict["epoch"]
        history = self.history[bestEp]
        
        # Filtra e limpa as chaves para o formatMetrics
        trainMetrics = {k.replace("train", "").lower(): v for k, v in history.items() if k.startswith("train") and "Loss" not in k}
        valMetrics = {k.replace("val", "").lower(): v for k, v in history.items() if k.startswith("val") and "Loss" not in k}
        
        return bestEp, history["trainLoss"], history["valLoss"], trainMetrics, valMetrics
    
    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "best": self.bestStateDict, # Tudo da melhor época
            "history": self.history,    # O progresso de todas as épocas
        }

        if extra: checkpoint["extra"] = extra

        torch.save(checkpoint, str(path))
        print(f"💾 Checkpoint saved to '{path}'")

    def _runEpoch(self, loader, training=True):
        self.Metrics.reset()
        self.model.train() if training else self.model.eval()

        totalLoss = 0
        with tqdm(loader, desc=f"Running {('training' if training else 'validation')}", unit="batch", leave=False) as pbar:
            for batch in pbar:
                images = batch["image"].to(self.device, non_blocking=True)
                masks = batch["mask"].to(self.device, non_blocking=True).float()

                with torch.set_grad_enabled(training):
                    if training: self.optimizer.zero_grad(set_to_none=True)

                    # Forward
                    outputs = self.model(images)
                    if isinstance(outputs, tuple): outputs = outputs[0]
                    loss = self.criterion(outputs, masks)

                    # Backward e step
                    if training:
                        # self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                    
                totalLoss += loss.item() * images.size(0)
                currAvgLoss = totalLoss / (pbar.n + 1)
                pbar.set_postfix(loss=f"{currAvgLoss:.5f}")
                self.Metrics.update(outputs.detach().cpu(), masks.detach().cpu())

        avgLoss = totalLoss / len(loader.dataset)
        return avgLoss, self.Metrics.compute()

    def fit(self, epochs):
        self.isTrainingStopped = False
        self.history = []
        width = 133

        for epoch in range(epochs):
            
            if self.onEpochStart: self.onEpochStart(epoch, self) # Callback para customizações externas no início de cada época
            
            # Cabeçalho
            esCount = f"{self.earlyStopping.counter}/{self.earlyStopping.patience}" if self.earlyStopping else ""
            currentLr = self.optimizer.param_groups[0]['lr']
            bestEpoch = self.bestStateDict["epoch"] + 1 if self.bestStateDict else "N/A"
            schedulerCount = "N/A"
            if self.scheduler:
                badEpochs = getattr(self.scheduler, "num_bad_epochs", 0)
                patience = getattr(self.scheduler, "patience", "?")
                schedulerCount = f"{badEpochs}/{patience}"
            header = f" EPOCH {epoch + 1}/{epochs} (BEST: {bestEpoch} 🏆) | SCHEDULER COUNT {schedulerCount} (LR: {currentLr:.3e} 👣) | ES COUNT {esCount} "
            headerLine = f"\n{header.center(width, '=')}"
            print(headerLine)
            self._appendLog(headerLine)

            # Treinamento
            startTime = time.time()
            trainLoss, trainMetrics = self._runEpoch(self.trainLoader, True)
            line = self._formatMetrics("TRAIN", trainLoss, trainMetrics, time.time() - startTime, datetime.now().strftime("%H:%M"))
            self._appendLog(line)
            print(line)

            # Validação
            startTime = time.time()
            valLoss, valMetrics = self._runEpoch(self.valLoader, False)
            line = self._formatMetrics("VAL.", valLoss, valMetrics, time.time() - startTime, datetime.now().strftime("%H:%M"))
            self._appendLog(line)
            print(line)
            
            # Melhor modelo
            lossGap = max(0, valLoss - trainLoss)
            baseScore = np.power((valMetrics["recall"]**2 * valMetrics["precision"] * valMetrics["iou"]**2), 1/5)
            stabilityFactor = np.exp(-lossGap * 10)
            score = baseScore * stabilityFactor
            # score = 0.55 * valMetrics["recall"] + 0.45 * valMetrics["iou"]
            if score > self.bestScore:
                self.bestScore = score
                self.bestStateDict = {
                    "weights": copy.deepcopy(self.model.state_dict()),
                    "optimizer": copy.deepcopy(self.optimizer.state_dict()),
                    "scheduler": copy.deepcopy(self.scheduler.state_dict()) if self.scheduler else None,
                    "epoch": epoch,
                    "valLoss": valLoss,
                    "valMetrics": valMetrics
                }

            # Histórico
            self.history.append({
                "epoch": epoch,
                "currentLr": currentLr,
                "trainLoss": trainLoss,
                "valLoss": valLoss,
                **{f"train{k.capitalize()}": v for k, v in trainMetrics.items()},
                **{f"val{k.capitalize()}": v for k, v in valMetrics.items()},
            })

            # Early stopping
            if self.scheduler: self.scheduler.step(score) #.step(valLoss)
            if self.earlyStopping and self.earlyStopping.step(score):
                self.isTrainingStopped = True
                break
        
        # Rodapé
        if not self.isTrainingStopped: footer = f"** ✅ Training COMPLETED with the best results of the epoch {self.bestStateDict['epoch'] + 1 if self.bestStateDict else 'N/A'} **"
        else: footer = f"** ⛔ Training INTERRUPTED with the best result of the epoch {self.bestStateDict['epoch'] + 1 if self.bestStateDict else 'N/A'}**"
        footerLine = f"\n{footer.center(width, '=')}"
        print(footerLine)
        self._appendLog(footerLine)
        
        # Resumo do melhor resultado
        bestEp, trainLoss, valLoss, trainMetrics, valMetrics = self._getBestMetricsInHistory()
        if bestEp is not None:
            summaryHeader = f" BEST EPOCH: {bestEp + 1} 🌟"
            self._appendLog(f"\n{summaryHeader.center(width, '=')}")
            
            trainLine = self._formatMetrics("TRAIN", trainLoss, trainMetrics)
            valLine = self._formatMetrics("VAL.", valLoss, valMetrics)
            trainLine = trainLine.center(width)
            valLine = valLine.center(width)
            
            summaryBlock = f"{trainLine}\n{valLine}\n{'='*width}\n"
            print(summaryBlock)
            self._appendLog(summaryBlock)

        return self.history, self.bestStateDict

    def evaluate(self, loader, suffix="TEST"):

        startTime = time.time()
        
        with torch.no_grad():
            loss, metrics = self._runEpoch(loader, False)
        cm = self.Metrics.getConfusionMatrix()
        
        header = f" {suffix} METRICS 🔍 ".center(133, "=")
        line = self._formatMetrics(suffix, loss, metrics, time.time() - startTime, datetime.now().strftime("%H:%M"))
        self._appendLog("\n\n" + header + "\n" + line)
        print(header + "\n" + line)
        
        return loss, metrics, cm