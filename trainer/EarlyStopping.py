
class EarlyStopping:
    def __init__(self, patience=10, minDelta=0.005, mode="min"):
        self.patience = patience
        self.minDelta = minDelta
        self.mode = mode

        self.best = None
        self.counter = 0
        self.shouldStop = False

    def step(self, metric):
        if self.best is None:
            self.best = metric
            return False

        if self.mode == "min": improvement = self.best - metric
        else: improvement = metric - self.best

        if improvement > self.minDelta:
            self.best = metric
            self.counter = 0
        else: self.counter += 1

        if self.counter >= self.patience: self.shouldStop = True

        return self.shouldStop