import torch
import copy
import numpy as np

from torch.utils.data import DataLoader, TensorDataset

def _prepare_inputs(dataset):
    gestures = []

    for gesture in dataset.get_gestures():
        if len(gesture) != 1:
            raise ValueError("Only single-stroke gestures supported.")

        stroke = np.asarray(gesture[0], dtype=np.float32)

        if stroke.ndim != 2 or stroke.shape[1] != 3:
            raise ValueError("Expected stroke shape (T, 3).")

        gestures.append(stroke.T)

    return torch.from_numpy(np.stack(gestures))

class CNNClassifier(torch.nn.Module):
    def __init__(self, num_layers, receptive_field, hidden_size, num_classes):
        super().__init__()

        self.convolutions = torch.nn.ModuleList([torch.nn.Conv1d(3, hidden_size, receptive_field, padding=receptive_field // 2)])

        for i in range(num_layers-1):
            self.convolutions.append(torch.nn.Conv1d(hidden_size, hidden_size, receptive_field, padding=receptive_field // 2))

        self.head = torch.nn.Linear(hidden_size, num_classes)

        self.activation = torch.nn.Tanh()

    def forward(self, x):
        for conv in self.convolutions:
            x = conv(x)
            x = self.activation(x)

        x = x.mean(dim=-1)
        return self.head(x)

    @torch.no_grad()
    def predict(self, x):
        self.eval()

        logits = self.forward(x)
        probabilities = torch.softmax(logits, dim=1)
        labels = probabilities.argmax(dim=1)

        return labels, probabilities


class TorchModel():
    def __init__(self, input_mode, seed=0, model_type='cnn', num_layers=3, receptive_field=3, hidden_size=64, epochs=20, batch_size=64, learning_rate=1e-3, patience=10, num_classes=None, sample_unit="gesture", class_index=0, device=None):
        if input_mode != "trajectories" or model_type != "cnn":
            raise ValueError("Only Trajectories CNN processing implemented yet.")

        if sample_unit != "gesture":
            raise ValueError("Only gesture-level classification supported.")

        if epochs < 1 or batch_size < 1 or patience < 1:
            raise ValueError("Invalid training parameters.")

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        self.seed = seed
        self.num_layers = num_layers
        self.receptive_field = receptive_field
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.num_classes = num_classes
        self.class_index = class_index
        self.model_type = model_type

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = None
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def _encode_labels(self, dataset):
        labels = np.asarray(dataset.get_class(self.class_index))

        if labels.ndim != 1:
            raise ValueError("Expected one-dimensional class labels.")

        try:
            indices = [self.class_to_index[label] for label in labels]
        except KeyError as exc:
            raise ValueError(f"Unknown class label: {exc}") from exc

        return torch.tensor(indices, dtype=torch.long)

    def _loader(self, dataset, shuffle):
        x = _prepare_inputs(dataset)
        y = self._encode_labels(dataset)

        if len(x) != len(y):
            raise ValueError("Gestures and labels must match.")

        return DataLoader(TensorDataset(x, y), batch_size=self.batch_size, shuffle=shuffle, generator=torch.Generator().manual_seed(self.seed))

    def fit(self, train, valid):
        torch.manual_seed(self.seed)

        self.classes_ = np.unique(train.get_class(self.class_index))

        if len(self.classes_) < 2:
            raise ValueError("At least two classes required.")

        if (self.num_classes is not None and self.num_classes != len(self.classes_)):
            raise ValueError("num_classes does not match training data.")

        self.class_to_index = {label: i for i, label in enumerate(self.classes_)}

        train_loader = self._loader(train, shuffle=True)
        valid_loader = (self._loader(valid, shuffle=False) if valid is not None else None)

        if self.model_type == 'cnn':
            self.model = CNNClassifier(self.num_layers, self.receptive_field, self.hidden_size, len(self.classes_)).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        best_loss = float("inf")
        best_state = None
        bad_epochs = 0

        for epoch in range(self.epochs):
            self.model.train()

            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                optimizer.zero_grad()

                logits = self.model(x)
                loss = self.loss_fn(logits, y)

                loss.backward()
                optimizer.step()

            if valid_loader is None:
                continue

            self.model.eval()

            total_loss = 0.0
            total_samples = 0

            with torch.no_grad():
                for x, y in valid_loader:
                    x = x.to(self.device)
                    y = y.to(self.device)

                    logits = self.model(x)
                    loss = self.loss_fn(logits, y)

                    total_loss += loss.item() * len(y)
                    total_samples += len(y)

                val_loss = total_loss / total_samples

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())

                bad_epochs = 0
            else:
                bad_epochs += 1

                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self

    def predict(self, test):
        if self.model is None:
            raise RuntimeError("Model has not been fitted.")

        x = _prepare_inputs(test)

        loader = DataLoader(TensorDataset(x), batch_size=self.batch_size, shuffle=False)

        predicted_indices = []
        predicted_probabilities = []

        for (batch,) in loader:
            batch = batch.to(self.device)

            labels, probabilities = self.model.predict(batch)

            predicted_indices.append(labels.cpu().numpy())
            predicted_probabilities.append(probabilities.cpu().numpy())

        indices = np.concatenate(predicted_indices)
        probabilities = np.concatenate(predicted_probabilities)

        return self.classes_[indices], probabilities

    