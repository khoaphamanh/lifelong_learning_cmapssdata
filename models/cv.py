from transformers_model import TransformerVAE
import torch
import torch.nn as nn
import numpy as np
import sys
import os
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from train import LifeLongLearningCMAPSS


class CrossValidation(LifeLongLearningCMAPSS):
    def __init__(self, name_subset):
        super().__init__(name_subset)

    def cross_validation(self):
        pass
