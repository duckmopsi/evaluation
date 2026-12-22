import torch
import random
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class RNNModel(torch.nn.Module):
    def __init__(self, input_length, output_length):
        super().__init__()

        self.output_length = output_length

        self.rnn = torch.nn.GRU(input_size=2, hidden_size=64, batch_first=True)
        self.fc = torch.nn.Linear(in_features=64, out_features=output_length * 2)

        self.activation = torch.nn.Tanh()

    def forward(self, x):
        _, x = self.rnn(x)
        x = self.activation(x[-1])
        x = self.fc(x)
        x = self.activation(x)

        return x.reshape(-1, self.output_length, 2)

def build_model(input_length, output_length):
    return RNNModel(input_length=input_length, output_length=output_length)


class Coherence:
    def __init__(self, input_length=16, output_length=8, epochs=20, batch_size=64, seed=0, learning_rate=1e-3):
        self.seed = seed
        self.input_length = input_length
        self.output_length = output_length
        self.epochs = epochs
        self.batch_size = batch_size

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = build_model(input_length=input_length, output_length=output_length).to(self.device)
        
        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        self.best_valid_loss = float("inf")
        self.is_fitted = False

    def _make_windows(self, dataset):
        """
        Input Dataset with (x, y) with fixed dt
        Output X: (N, input_length, 2), Y: (N, output_length, 2)
        """

        if dataset.representation != "position":
            raise ValueError("Coherence requires position data.")

        if not dataset.pos_normalized:
            raise ValueError("Coherence requires normalized positions.")

        if dataset.padded:
            raise ValueError("Coherence requires unpadded gestures.")

        if dataset.dt is None or not np.isfinite(dataset.dt) or dataset.dt <= 0:
            raise ValueError("Coherence requires a fixed sampling interval.")

        inputs = []
        targets = []

        window_length = self.input_length + self.output_length

        for gesture in dataset.get_gestures():
            for stroke in gesture:
                stroke = np.asarray(stroke, dtype=np.float32)

                if stroke.ndim != 2 or stroke.shape[1] < 2:
                    raise ValueError("Expected strokes with XY coordinates.")

                if not np.isfinite(stroke).all():
                    raise ValueError("Non-finiete stroke values.")

                if len(stroke) < window_length:
                    continue

                xy = stroke[:, :2]

                if np.any(np.abs(xy) > 1.0 + 1e-6):
                    raise ValueError("XY coordinates must be within [-1, 1].")

                for start in range(len(xy) - window_length + 1):
                    inputs.append(xy[start:start + self.input_length])
                    targets.append(xy[start + self.input_length:start + window_length])

        if not inputs:
            raise ValueError("No valid prediction windows available.")

        return (torch.tensor(np.stack(inputs), dtype=torch.float32), torch.tensor(np.stack(targets), dtype=torch.float32))

    def _make_loader(self, dataset, shuffle=False):
        X, Y = self._make_windows(dataset)

        return DataLoader(TensorDataset(X, Y), batch_size=self.batch_size, shuffle=shuffle)

    def _evaluate_loader(self, loader):
        self.model.eval()

        total_loss = 0.0
        total_elements = 0

        with torch.no_grad():
            for X, Y in loader:
                X = X.to(self.device)
                Y = Y.to(self.device)

                predictions = self.model(X)

                squared_errors = (predictions - Y).square()
                total_loss += squared_errors.sum().item()
                total_elements += squared_errors.numel()

        return total_loss / total_elements

    def fit(self, real_train, real_valid):
        if real_train.dt != real_valid.dt:
            raise ValueError("Sampling intervals must match.")

        self.dt = real_train.dt

        train_loader = self._make_loader(real_train, shuffle=True)
        valid_loader = self._make_loader(real_valid)

        best_state = None

        for epoch in range(self.epochs):
            self.model.train()

            for X, Y in train_loader:
                X = X.to(self.device)
                Y = Y.to(self.device)

                self.optimizer.zero_grad()

                predictions = self.model(X)
                loss = self.loss_fn(predictions, Y)

                loss.backward()
                self.optimizer.step()

            valid_loss = self._evaluate_loader(valid_loader)

            if valid_loss < self.best_valid_loss:
                self.best_valid_loss = valid_loss
                best_state = {
                    key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
                }

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.is_fitted = True
        return self

    def evaluate(self, real_test, synth_test):
        if not self.is_fitted:
            raise RuntimeError("Call fit() before evaluate().")

        real_loader = self._make_loader(real_test)
        synth_loader = self._make_loader(synth_test)

        real_mse = self._evaluate_loader(real_loader)
        synth_mse = self._evaluate_loader(synth_loader)

        return {
            "real_mse": real_mse,
            "synthetic_mse": synth_mse,
            "real_rmse": float(np.sqrt(real_mse)),
            "synthetic_rmse": float(np.sqrt(synth_mse)),
            "mse_difference": synth_mse - real_mse
        }