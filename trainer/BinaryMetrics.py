import torch

class BinaryMetrics:
    def __init__(self, threshold=0.5, applySigmoid=False):
        self.threshold = threshold
        self.applySigmoid = applySigmoid
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0 

    def _binarize(self, preds):
        if self.applySigmoid: preds = torch.sigmoid(preds)
        return (preds > self.threshold).int()

    def update(self, preds, targets):
        preds = self._binarize(preds)
        targets = targets.int()

        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()

    def compute(self):
        eps = 1e-8

        acc = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        prec = self.tp / (self.tp + self.fp + eps)
        rec = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1-score": f1,
            "iou": iou
        }

    def getConfusionMatrix(self):
        return torch.tensor([
            [self.tn, self.fp],
            [self.fn, self.tp]
        ])