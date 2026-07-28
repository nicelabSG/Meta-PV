import torch
import torch.nn as nn
import numpy as np

from typing import Dict, List, Optional, Tuple
from torchmeta.utils.gradient_based import gradient_update_parameters

from sam import SAM

def compute_theil_index(loss_list):
    # loss_list: list of scalar tensors (e.g., [tensor(0.1), tensor(0.2), ...])
    losses = torch.stack(loss_list)  # (M,)
    # M = losses.shape[0]
    
    # mean_loss를 상수화 
    mean_loss = losses.mean()
    # mean_loss를 함수화
    # mean_loss = losses.mean()
    
    epsilon = 1e-12  # to prevent log(0)
    ratio = losses / (mean_loss + epsilon)
    
    return torch.mean(ratio * torch.log(ratio + epsilon))


def train_maml(num_shots : int,
               device : str,
               task_batch : Dict[str, List[torch.Tensor]],
               task_batch_size,
               inner_steps : int,
               step_size : float,
               model,
               criterion : nn.MSELoss,
               optimizer) -> float:
    
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    outer_loss = torch.tensor(0.0, device=device)
    # print(f"xs size : {xs.size()}, ys size : {ys.size()}")
    # batch size N번 진행
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        # print(f"task_batch_size : {task_batch_size}, num_shots : {num_shots}")
        # print(f"support_x:{support_x.size()}, support_y:{support_y.size()}")
        # print(f"query_x:{query_x.size()}, query_y:{query_y.size()}")
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)
            
            inner_loss = criterion(support_pred, support_y)
            
            # params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        query_pred = model(query_x, params=params)

        outer_loss += criterion(query_pred, query_y)

    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    model.zero_grad()
    outer_loss.backward()
    optimizer.step()

    return outer_loss.item()


def val_maml(num_shots: int,
             device: str,
             task_batch: Dict[str, List[torch.Tensor]],
             task_batch_size,
             inner_steps : int,
             step_size : float,
             model,
             criterion: nn.MSELoss) -> float:
    
    model = model.to(device)
    model.eval()
    
    xs, ys = task_batch
    
    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)

    outer_loss = torch.tensor(0.0, device=device)
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)

            inner_loss = criterion(support_pred, support_y)
            
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
            
        query_pred = model(query_x, params=params)
        
        outer_loss += criterion(query_pred, query_y) 

    outer_loss.div_(len(task_batch[0]))
    
    return outer_loss.item()


def train_maml_for_transformer(num_shots : int,
                               device : str,
                               task_batch : Dict[str, List[torch.Tensor]],
                               task_batch_size,
                               inner_steps : int,
                               step_size : float,
                               model,
                               criterion : nn.MSELoss,
                               optimizer) -> float:
    
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    outer_loss = torch.tensor(0.0, device=device)
    # print(f"xs size : {xs.size()}, ys size : {ys.size()}")
    # batch size N번 진행
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x.unsqueeze(1))
            inner_loss = criterion(support_pred, support_y.unsqueeze(1))
            
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x.unsqueeze(1), params=params)

        outer_loss += criterion(query_pred, query_y.unsqueeze(1))

    outer_loss.div_(len(task_batch[0]))
    
    model.zero_grad()
    outer_loss.backward()
    optimizer.step()

    return outer_loss.item()


def val_maml_for_transformer(num_shots: int,
                             device: str,
                             task_batch: Dict[str, List[torch.Tensor]],
                             task_batch_size,
                             inner_steps : int,
                             step_size : float, 
                             model,
                             criterion: nn.MSELoss) -> float:
    
    model = model.to(device)
    model.eval()
    
    xs, ys = task_batch
    
    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)

    outer_loss = torch.tensor(0.0, device=device)
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x.unsqueeze(1))
            inner_loss = criterion(support_pred, support_y.unsqueeze(1))
            
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x.unsqueeze(1), params=params)
        
        outer_loss += criterion(query_pred, query_y.unsqueeze(1))
    
    outer_loss.div_(len(task_batch[0]))
    
    return outer_loss.item()



def train_taml(num_shots : int,
               device : str,
               task_batch : Dict[str, List[torch.Tensor]],
               task_batch_size,
               inner_steps : int,
               step_size : float,  
               inequlity_rate : float,
               model,
               criterion : nn.MSELoss,
               optimizer) -> float:
    
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    
    outer_loss = torch.tensor(0.0, device=device)
    
    # Task 크기 M 번 진행
    task_loss_list = []
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x), query_y)
        task_loss_list.append(task_loss)
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)
            
            inner_loss = criterion(support_pred, support_y)
            
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x, params=params)

        outer_loss += criterion(query_pred, query_y)
    
    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    # task에 따른 inequlity value 계산
    inequality_values = compute_theil_index(task_loss_list)    
    outer_loss = outer_loss + (inequlity_rate * inequality_values)
    
    model.zero_grad()
    outer_loss.backward()
    optimizer.step()
    
    return outer_loss.item()


def val_taml(num_shots: int,
             device: str,
             task_batch: Dict[str, List[torch.Tensor]],
             task_batch_size,
             inner_steps : int,
             step_size : float,  
             inequlity_rate : float,             
             model,
             criterion: nn.MSELoss) -> float:
    
    model = model.to(device)
    model.eval()
    
    xs, ys = task_batch
    
    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)

    outer_loss = torch.tensor(0.0, device=device)

    # Task 크기 M 번 진행
    task_loss_list = []

    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x), query_y)
        task_loss_list.append(task_loss)        
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)

            inner_loss = criterion(support_pred, support_y)
            
            # params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x, params=params)
        
        outer_loss += criterion(query_pred, query_y) # batch size로 나눔 완료

    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    # task에 따른 inequlity value 계산
    inequality_values = compute_theil_index(task_loss_list)
    outer_loss = outer_loss + (inequlity_rate * inequality_values)    
    
    return outer_loss.item()


def train_taml_with_sam(num_shots : int,
                        device : str,
                        task_batch : Dict[str, List[torch.Tensor]],
                        task_batch_size,
                        inner_steps : int,
                        inequlity_rate : float,
                        model,
                        criterion : nn.MSELoss,
                        optimizer) -> float:
                
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    
    outer_loss = torch.tensor(0.0, device=device)
    
    # Task 크기 M 번 진행
    task_loss_list = []
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x), query_y)
        task_loss_list.append(task_loss)
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)
            
            inner_loss = criterion(support_pred, support_y)
            
            params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            # params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x, params=params)
        
        outer_loss += criterion(query_pred, query_y)
    
    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    # task에 따른 inequlity value 계산
    inequality_values = compute_theil_index(task_loss_list)    
    outer_loss = outer_loss + (inequlity_rate * inequality_values)
    
    # first forward-backward pass
    outer_loss.backward()
    optimizer.first_step(zero_grad=True)

    # second forward-backward pass
    outer_loss.backward()
    optimizer.second_step(zero_grad=True)
    
    model.zero_grad()    

    return outer_loss.item()




##################################
def train_maml_with_task_loss(num_shots : int,
                              device : str,
                              task_batch : Dict[str, List[torch.Tensor]],
                              task_batch_size,
                              inner_steps : int,
                              step_size : float,  
                              model,
                              criterion : nn.MSELoss,
                              optimizer) -> float:
    
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    outer_loss = torch.tensor(0.0, device=device)
    
    # Task 크기 M 번 진행
    task_loss_list = []
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x), query_y)
        task_loss_list.append(task_loss)
        
        # print(f"task_batch_size : {task_batch_size}, num_shots : {num_shots}")
        # print(f"support_x:{support_x.size()}, support_y:{support_y.size()}")
        # print(f"query_x:{query_x.size()}, query_y:{query_y.size()}")
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x)
            
            inner_loss = criterion(support_pred, support_y)
            
            # params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x, params=params)

        outer_loss += criterion(query_pred, query_y)

    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    model.zero_grad()
    outer_loss.backward()
    optimizer.step()

    return outer_loss.item(), task_loss_list


def train_taml_for_transformer(num_shots : int,
                               device : str,
                               task_batch : Dict[str, List[torch.Tensor]],
                               task_batch_size,
                               inner_steps : int,
                               step_size : float,
                               inequlity_rate : float,
                               model,
                               criterion : nn.MSELoss,
                               optimizer) -> float:
    
    model = model.to(device)
    
    model.train()
    
    xs, ys = task_batch

    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)
    
    outer_loss = torch.tensor(0.0, device=device)
    
    # Task 크기 M 번 진행
    task_loss_list = []
        
    # print(f"xs size : {xs.size()}, ys size : {ys.size()}")
    # batch size N번 진행
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x.unsqueeze(1)), query_y.unsqueeze(1))
        task_loss_list.append(task_loss)
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x.unsqueeze(1))
            inner_loss = criterion(support_pred, support_y.unsqueeze(1))
            
            # params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x.unsqueeze(1), params=params)

        outer_loss += criterion(query_pred, query_y.unsqueeze(1))

    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    # task에 따른 inequlity value 계산
    inequality_values = compute_theil_index(task_loss_list)    
    outer_loss = outer_loss + (inequlity_rate * inequality_values)
    
    model.zero_grad()
    outer_loss.backward()
    optimizer.step()

    return outer_loss.item()


def val_taml_for_transformer(num_shots: int,
                             device: str,
                             task_batch: Dict[str, List[torch.Tensor]],
                             task_batch_size,
                             inner_steps : int,
                             step_size : float,
                             inequlity_rate : float,
                             model,
                             criterion: nn.MSELoss) -> float:
    
    model = model.to(device)
    model.eval()
    
    xs, ys = task_batch
    
    support_xs = xs[:, :num_shots, :].to(device=device).type(torch.float)
    query_xs = xs[:, num_shots:, :].to(device=device).type(torch.float)
    support_ys = ys[:, :num_shots, :].to(device=device).type(torch.float)
    query_ys = ys[:, num_shots:, :].to(device=device).type(torch.float)

    outer_loss = torch.tensor(0.0, device=device)
    
    # Task 크기 M 번 진행
    task_loss_list = []
    
    for support_x, support_y, query_x, query_y in zip(support_xs, support_ys, query_xs, query_ys):
        
        task_loss = criterion(model(query_x.unsqueeze(1)), query_y.unsqueeze(1))
        task_loss_list.append(task_loss)
        
        for step in np.arange(inner_steps):
            
            support_pred = model(support_x.unsqueeze(1))
            inner_loss = criterion(support_pred, support_y.unsqueeze(1))
            
            # params = gradient_update_parameters(model, inner_loss, step_size=0.01, first_order=False)
            params = gradient_update_parameters(model, inner_loss, step_size=step_size, first_order=False)
        
        query_pred = model(query_x.unsqueeze(1), params=params)
        
        outer_loss += criterion(query_pred, query_y.unsqueeze(1)) # batch size로 나눔 완료
    
    # 추가 작업
    outer_loss.div_(len(task_batch[0]))
    
    # task에 따른 inequlity value 계산
    inequality_values = compute_theil_index(task_loss_list)
    outer_loss = outer_loss + (inequlity_rate * inequality_values)        
    
    return outer_loss.item()