from dataclasses import dataclass
from dataset_loader.dataset import Dataset
from .runners.torch import TorchModel
from .runners.sklearn import SklearnModel
from .data import augment_training_data
from .metrics import compute_metrics

import numpy as np

@dataclass
class DataSplits:
    train: Dataset
    valid: Dataset | None
    test: Dataset

class ClassificationRunner():
    def __init__(self, real, synth, backbone='torch', input_mode='both', sample_unit="gesture", model_kwargs=None):
        if (input_mode == 'both' or input_mode == 'trajectories') and backbone == 'sklearn':
            raise ValueError(f"Cannot use input mode {input_mode} and sklearn backbone.")

        self.input_mode = input_mode
        self.sample_unit = sample_unit

        self.real_datasplits = DataSplits(real[0], real[1], real[2])
        self.synth_datasplits = DataSplits(synth[0], synth[1], synth[2])
        if backbone == 'torch':
            self.model_class = TorchModel
        elif backbone == 'sklearn':
            self.model_class = SklearnModel
        else:
            raise ValueError(f"Unknown Backbone Metric {backbone}")

        self.model_kwargs = model_kwargs or {}

    def _run(self, train, valid, test, seed, input_mode):
        model = self.model_class(input_mode, seed, sample_unit=self.sample_unit, **self.model_kwargs)

        model.fit(train, valid)

        predictions, probabilities = model.predict(test)

        class_index = self.model_kwargs.get("class_index", 0)
        true_labels = np.asarray(test.get_class(class_index))

        if not np.isin(true_labels, model.classes_).all():
            raise ValueError("Test dataset contains unknown classes.")
        
        return compute_metrics(y_true=true_labels, y_pred_labels=predictions, y_pred_probs=probabilities, classes=model.classes_)

    def trtr(self, seed=0):
        return self._run(self.real_datasplits.train, self.real_datasplits.valid, self.real_datasplits.test, seed=seed, input_mode=self.input_mode)

    def tstr(self, seed=0):
        return self._run(self.synth_datasplits.train, self.synth_datasplits.valid, self.real_datasplits.test, seed=seed, input_mode=self.input_mode)

    def trts(self, seed=0):
        return self._run(self.real_datasplits.train, self.real_datasplits.valid, self.synth_datasplits.test, seed=seed, input_mode=self.input_mode)

    def dau(self, ratio, seed=0):
        train = augment_training_data(self.real_datasplits.train, self.synth_datasplits.train, ratio=ratio, seed=seed, class_index=self.model_kwargs.get("class_index", 0))

        return self._run(train, self.real_datasplits.valid, self.real_datasplits.test, seed=seed, input_mode=self.input_mode)