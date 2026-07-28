import warnings
from typing import Any, Dict, Tuple

from torchmeta.utils.data import BatchMetaDataLoader
from torchmeta.utils.data import Task, MetaDataset

import torch
from torch.utils.data import Dataset, DataLoader

import torch.optim as optim
import numpy as np
import os

import datetime
import pandas as pd

warnings.filterwarnings(action="ignore")

# Meta Learning 학습을 위한 데이터 처리 I
# input(dayx24), target(24) 로 출력
class Make_Meta_Dataset():
    def __init__(self, df, num_samples_per_task):
        super(Make_Meta_Dataset, self).__init__()
        self.df = df
        self.num_samples_per_task = num_samples_per_task    # sample task 갯수 (Hyperparameter)
        self.num_tasks = len(np.unique(self.df['task_id'])) # 전체 task 갯수 정의
        self._time_window = None

    def __len__(self):
        return self.num_tasks 
    
    def __getitem__(self, index): 
        # e.g : 40개의 task가 있을때, 각 task에서 n x 2 (support/query)개의 데이터 추출하는 과정
        task = Meta_Task(index, self.df[self.df['task_id']==index], num_samples=self.num_samples_per_task)
        return task


# Meta Learning 학습을 위한 데이터 처리 II
class Meta_Task(Task):
    """
    data distribution object with interfaces designed for MAML.
    """
    def __init__(self, index, df, num_samples, np_random=None):
        super(Meta_Task, self).__init__(index, None)
        self.num_samples = num_samples 
        self.df = df.iloc[:,:-2]
        
        # 각 task에서 n-shot (support/query set)을 위한 sample 뽑는 과정
        if np_random is None:
            np_random = np.random.RandomState(None)
            
        indexes = np_random.randint(len(self.df), size=self.num_samples)
        
        # MLP 인 경우
        self._inputs = self.df.iloc[indexes, :168].values
        self._targets = self.df.iloc[indexes, 168:].values           
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, index):
        input, target = self._inputs[index], self._targets[index]
        return input, target


# Fine-Tuning을 위한 데이터 처리 과정
# online-learning (continual learning)
class CustomDataSet_24(Dataset):
    def __init__(self, df, mode, seq_len=1, stride=1):
        self.mode = mode
        self.seq_len = seq_len
        self.stride = stride
        self.input = df.iloc[:,:168].values
        self.target = df.iloc[:, 168:-2].values 
        #self.train_data = torch.stack()
        
    def __getitem__(self, index):
        'Generates one sample of data'
        if self.mode in ('train', 'val'):
            index = index*self.stride
            sequence = self.input[index]
            target = self.target[index]

            return sequence, target

        else:
            index = index*self.stride
            sequence = self.input[index]
            target = self.target[index]
            
            return sequence, target
    
    def __len__(self):
        num_of_idx = len(self.input)
        return num_of_idx
    
    def get_sample(self, sample_size):
        sample_idx = random.sample(range(len(self)), sample_size)
        return [img for img in self.train_data[sample_idx]]


# 모델 저장을 위한 함수
def save_model(output_folder: str, model, title: str) -> None:
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)
    filename = os.path.join(output_folder, title)

    with open(filename, "wb") as f:
        state_dict = model.state_dict()
        torch.save(state_dict, f)
    print("Model is saved in", filename)
    

# 저장된 모델을 불러오는 함수
def load_model(output_folder: str, model, title: str) -> None:
    
    filename = os.path.join(output_folder, title)
    model.load_state_dict(torch.load(filename))

    print("Model is loaded")    
    return model
