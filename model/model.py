import collections
import os
import warnings

import math
from typing import Dict, List, Optional, Tuple

from torchmeta.modules import MetaLinear, MetaConv1d, MetaMultiheadAttention, MetaModule, MetaSequential, MetaBatchNorm1d, MetaLayerNorm
from torchmeta.utils.data import BatchMetaDataLoader
from torchmeta.utils.gradient_based import gradient_update_parameters

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

# torchmeta 기반으로 구성된 MLP 모델
class TorchMetaPowerMLP(MetaModule):
    def __init__(self, in_dimension: int, fc_layer_size: int, out_dimension: int) -> None:
        super(TorchMetaPowerMLP, self).__init__()
        self.in_dimension = in_dimension
        self.out_dimension = out_dimension
        self.fc_layer_size = fc_layer_size # 64, 128, 256 (처음), 

        self.fc_in  = MetaLinear(self.in_dimension, self.fc_layer_size)
        self.fc_h1  = MetaLinear(self.fc_layer_size, self.fc_layer_size)
        self.fc_h2  = MetaLinear(self.fc_layer_size, self.fc_layer_size)
        self.fc_out = MetaLinear(self.fc_layer_size, self.out_dimension)
        
        self.linears = MetaSequential(self.fc_in,
                                      nn.ReLU(),
                                      self.fc_h1,
                                      nn.ReLU(),
                                      self.fc_h2,
                                      nn.ReLU(),                                      
                                      self.fc_out,
                                      nn.ReLU())

        torch.nn.init.xavier_uniform_(self.fc_in.weight)
        torch.nn.init.xavier_uniform_(self.fc_h1.weight)
        torch.nn.init.xavier_uniform_(self.fc_h2.weight)
        torch.nn.init.xavier_uniform_(self.fc_out.weight)
    
    def forward(self, x: torch.Tensor, params: Optional[collections.OrderedDict] = None) -> torch.Tensor:
        pred = self.linears(x, params=self.get_subdict(params, "linears"))
        return pred
    

# torchmeta 기반으로 구성된 CNN 모델
class TorchMetaPowerCNN(MetaModule):
    def __init__(self, in_channels: int, hidden_channel: int, hidden_layer: int, out_features: int) -> None:
        super(TorchMetaPowerCNN, self).__init__()
        self.in_channels = in_channels
        self.hidden_channel = hidden_channel
        self.hidden_layer = hidden_layer
        self.final_channel = int(hidden_channel/2)
        self.out_features = out_features
        
        self.convs = MetaSequential(self.convBlock(self.in_channels, self.hidden_channel, 3),
                                    self.convBlock(self.hidden_channel, self.hidden_channel, 3),
                                    self.convBlock(self.hidden_channel, self.final_channel, 3),
                                   )
        
        self.linear = MetaSequential(MetaLinear(self.final_channel*162, self.hidden_layer),
                                     nn.ReLU(),
                                     MetaLinear(self.hidden_layer, self.out_features),
                                     nn.ReLU())
        
        self.apply(self.init_xavier)
    
    @staticmethod
    def init_xavier(module):
        if isinstance(module, MetaConv1d):
            nn.init.xavier_uniform_(module.weight)
        if isinstance(module, MetaLinear):
            nn.init.xavier_uniform_(module.weight)    
            
    @classmethod
    def convBlock(cls, in_channels: int, out_channels: int, kernel_size: int) -> MetaSequential:
        return MetaSequential(MetaConv1d(in_channels, out_channels, kernel_size),
                              MetaBatchNorm1d(out_channels, momentum=1.0, track_running_stats=False),
                              nn.ReLU())
    
    def forward(self, x: torch.Tensor, params: Optional[collections.OrderedDict] = None) -> torch.Tensor:
        # 입력 형태 변환: [k-shot, 7*24] -> [k-shot, 1, 7*24]
        x = x.unsqueeze(1)        
        x_convs = self.convs(x, params=self.get_subdict(params, "convs"))
        x = x_convs.view(-1, self.final_channel*162) # Flatten
        pred = self.linear(x, params=self.get_subdict(params, "linear"))
        return pred

# torch 기반으로 구성된 MLP 모델
class PowerMLP(nn.Module):
    def __init__(self, in_features = 168, fc_layer_size = 128, out_features = 24):
        super(PowerMLP, self).__init__()
        self.hidden_size = fc_layer_size
        self.in_features = in_features
        self.out_size = out_features
        self.fc_in  = nn.Linear(in_features, self.hidden_size)
        self.fc_h1  = nn.Linear(self.hidden_size, self.hidden_size)
        self.fc_h2  = nn.Linear(self.hidden_size, self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, self.out_size)
        
        torch.nn.init.xavier_uniform_(self.fc_in.weight)
        torch.nn.init.xavier_uniform_(self.fc_h1.weight)
        torch.nn.init.xavier_uniform_(self.fc_h2.weight)
        torch.nn.init.xavier_uniform_(self.fc_out.weight)

    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = F.relu(self.fc_h1(x))
        x = F.relu(self.fc_h2(x))
        out = F.relu(self.fc_out(x))
        return out


### torch 기반으로 구성된 CNN 모델
class PowerCNN(nn.Module):
    def __init__(self, in_channels: int, hidden_channel: int, hidden_layer: int, out_features: int) -> None:
        super(PowerCNN, self).__init__()
        self.in_channels = in_channels
        self.hidden_channel = hidden_channel
        self.hidden_layer = hidden_layer
        self.final_channel = int(hidden_channel/2)
        self.out_features = out_features
        
        self.convs = nn.Sequential(self.convBlock(self.in_channels, self.hidden_channel, 3),
                                   self.convBlock(self.hidden_channel, self.hidden_channel, 3),
                                   self.convBlock(self.hidden_channel, self.final_channel, 3),
                                   )
        
        self.linear = nn.Sequential(nn.Linear(self.final_channel*162, self.hidden_layer),
                                    nn.ReLU(),
                                    nn.Linear(self.hidden_layer, self.out_features),
                                    nn.ReLU())
        
        self.apply(self.init_xavier)
        
    @staticmethod
    def init_xavier(module):
        if isinstance(module, nn.Conv1d):
            nn.init.xavier_uniform_(module.weight)
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)        
        
    @classmethod
    def convBlock(cls, in_channels: int, out_channels: int, kernel_size: int):
        return nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel_size),
                             nn.BatchNorm1d(out_channels, momentum=1.0, track_running_stats=False),
                             nn.ReLU())
    
    def forward(self, x: torch.Tensor, params: Optional[collections.OrderedDict] = None):
        # 입력 형태 변환: [batch, 7*24] -> [batch, 1, 7*24]
        x = x.unsqueeze(1)
        x_convs = self.convs(x)
        x = x_convs.view(-1, self.final_channel*162) # Flatten
        pred = self.linear(x)
        return pred
    

### torch 기반으로 구성된 Transformer 모델
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()       
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        #pe.requires_grad = False
        self.register_buffer('pe', pe)
        self.d_model = d_model

    def forward(self, x):
        return x + self.pe[:x.size(0), :].reshape(-1, self.d_model)  
    

class PowerTransformer(nn.Module):
    def __init__(self, feature_size=24*7, target_size=24*1, nhead=1, num_layers=1, dropout=0.1):
        super(PowerTransformer, self).__init__()
        self.model_type = 'Transformer'
        
        self.src_mask = None
        #self.pos_encoder = PositionalEncoding(feature_size)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=feature_size, nhead=nhead, dim_feedforward=64, dropout=dropout)
        #self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)        
        self.decoder = nn.Linear(feature_size, target_size)
        self.activation = nn.ReLU()
        self.init_weights()
        
    def init_weights(self):
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        output = self.encoder_layer(src)
        output = self.activation(output)
        
        output = self.decoder(output)
        output = self.activation(output)
        return output

    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
## Meta Learning : Transformer
class TorchMetaTransformerEncoderLayer(MetaModule):
    def __init__(self, in_dimension, nhead, dim_feedforward=64, dropout=0.1, activation="relu") -> None:
        super(TorchMetaTransformerEncoderLayer, self).__init__()
        self.self_attn = MetaMultiheadAttention(in_dimension, nhead)
        self.in_dimension = in_dimension
        
        # Implementation of Feedforward model
        self.linear1 = MetaLinear(self.in_dimension, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = MetaLinear(dim_feedforward, self.in_dimension)

        self.norm1 = MetaLayerNorm(in_dimension)
        self.norm2 = MetaLayerNorm(in_dimension)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, params: Optional[collections.OrderedDict] = None) -> torch.Tensor:
        src2 = self.self_attn(src, src, src, params=self.get_subdict(params, "self_attn"))[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src, params=self.get_subdict(params, "norm1"))
        src2 = self.linear2(self.dropout(self.linear1(src, params=self.get_subdict(params, "linear1"))), params=self.get_subdict(params, "linear2")) # 3.
        src = src + self.dropout2(src2)
        pred = self.norm2(src, params=self.get_subdict(params, "norm2"))
        return pred
    
    
class TorchMetaPowerTransformer(MetaModule):
    def __init__(self, feature_size=24*7, target_size=24*1, nhead=1, num_layers=1, dropout=0.1):
        super(TorchMetaPowerTransformer, self).__init__()
        self.model_type = 'Transformer'
        
        self.src_mask = None
        # self.pos_encoder = PositionalEncoding(feature_size)
        self.encoder_layer = TorchMetaTransformerEncoderLayer(in_dimension=feature_size, nhead=nhead, dropout=dropout)
        # self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.decoder = MetaLinear(feature_size, target_size)
        self.activation = nn.ReLU()
        self.init_weights()
        
    def init_weights(self):
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, params: Optional[collections.OrderedDict] = None) -> torch.Tensor:
        output = self.encoder_layer(src, params=self.get_subdict(params, "encoder_layer"))
        output = self.decoder(output, params=self.get_subdict(params, "decoder"))
        output = self.activation(output)
        return output