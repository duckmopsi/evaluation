from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid


class SklearnModel():
    def __init__(self, input_mode, seed=0, model_type='svm', **model_kwargs):
        if model_type=='svm':
            self.param_grid = {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", 0.01, 0.1]
            }
            self.model = SVC(random_state=seed, **model_kwargs)

        self.input_mode = input_mode

    def fit(self, train, valid=None):
        if self.param_grid is not None:
            pass
        self.model.fit(train.get_gestures(), train.get_classes())

    def predict(self, test):
        return self.model.predict(test.get_gestures())