from sklearn.metrics import mean_squared_error
import numpy as np


def NMAE10(actual, pred):
    y_true_  = actual > 0.1
    length = np.sum(y_true_)
    nmae10 = round(100*np.sum(y_true_*np.abs(actual - pred))/length, 4)
    return nmae10

def _error(actual: np.ndarray, predicted: np.ndarray):
    """ Simple error """
    return actual - predicted

def MSE(actual: np.ndarray, predicted: np.ndarray):
    """ Mean Squared Error """
    return np.mean(np.square(_error(actual, predicted)))


def RMSE(actual: np.ndarray, predicted: np.ndarray):
    """ Root Mean Squared Error """
    return np.sqrt(MSE(actual, predicted))


def NRMSE(actual: np.ndarray, predicted: np.ndarray):
    """ Normalized Root Mean Squared Error """
    # return rmse(actual, predicted) / (actual.max() - actual.min()) 
    return RMSE(actual, predicted) / (actual.max() - actual.min())

# evaluation metric 변형 (epsilon) 적용
def MAPE(y_true, y_pred):
    epsilon = np.finfo(np.float64).eps
    return 100/len(y_true) * np.sum(np.abs(y_pred - y_true) / np.maximum(np.abs(y_true), epsilon))

def SMAPE(y_true, y_pred):
    # epsilon = np.finfo(np.float64).eps
    # 
    epsilon = 1e-6
    return 100/len(y_true) * np.sum(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + epsilon))

