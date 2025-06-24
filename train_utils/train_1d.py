import torch
import torch.nn.functional as F
from .utils import save_checkpoint
from .losses import LpLoss
import wandb
from tqdm import tqdm
import time
import os

def test_model(model, test_loader, device):
    """Test the model and return predictions and L2 error."""
    model.eval()
    myloss = LpLoss(size_average=False)
    
    total_samples = len(test_loader.dataset)
    test_l2 = 0.0
    
    with torch.no_grad():
        for idx, (x, y) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)
            out = model(x).squeeze()
            test_l2 += myloss(out, y).item()
    
    avg_test_l2 = test_l2 / total_samples
    # print(total_samples)
    # print(f'Final Test L2: {avg_test_l2:.6f}')
    return avg_test_l2

def train_1d_operator(model,
                     train_loader,
                     test_loader,
                     optimizer, scheduler,
                     config,
                     rank=0,
                     log=False,
                     project='PINO-1d-default',
                     group='default',
                     tags=['default'],
                     use_tqdm=False,
                     profile=False):
    '''
    train PINO on Burgers equation
    Args:
        model: neural operator model
        train_loader: training data loader
        test_loader: test data loader
        optimizer: optimizer
        scheduler: learning rate scheduler
        config: configuration dictionary
        rank: device rank
        log: whether to use wandb logging
        project: wandb project name
        group: wandb group name
        tags: wandb tags
        use_tqdm: whether to use tqdm progress bar
        profile: whether to use profiler
    '''
    
    if rank == 0 and wandb and log:
        run = wandb.init(project=project,
                        entity=config['log']['entity'],
                        group=group,
                        name=config['log']['name'],
                        config=config,
                        tags=tags, reinit=True,
                        settings=wandb.Settings(start_method="fork"))
    
    data_weight = config['train'].get('xy_loss', 1.0)
    f_weight = config['train'].get('f_loss', 0.0)
    
    model.train()
    myloss = LpLoss(size_average=True)
    
    if use_tqdm:
        pbar = tqdm(range(config['train']['epochs']), dynamic_ncols=True, smoothing=0.1)
    else:
        pbar = range(config['train']['epochs'])
    
    # best_test_l2 = float('inf')
    
    for epoch in pbar:
        # Training
        model.train()
        loss_dict = {
            'train_loss': 0.0,
            'data_loss': 0.0,
            'f_loss': 0.0,
        }
        
        for x, y in train_loader:
            x, y = x.to(rank), y.to(rank)
            batch_size = x.shape[0]
            
            optimizer.zero_grad()
            
            # Data loss
            if data_weight > 0:
                pred = model(x).squeeze(dim=-1)
                data_loss = myloss(pred.view(batch_size, -1), y.view(batch_size, -1))
            else:
                data_loss = torch.tensor(0.0).to(rank)
            
            # PDE loss (if implemented)
            if f_weight > 0:
                f_loss = torch.tensor(0.0).to(rank)
            else:
                f_loss = torch.tensor(0.0).to(rank)
            
            # Total loss
            loss = data_weight * data_loss + f_weight * f_loss
            loss.backward()
            optimizer.step()
            
            # Accumulate losses
            loss_dict['train_loss'] += loss.item() * batch_size
            loss_dict['data_loss'] += data_loss.item() * batch_size
            loss_dict['f_loss'] += f_loss.item() * batch_size
        
        scheduler.step()

        if config['log'].get('print_log', True) and (
            epoch in [0, config['train']['epochs']-1] or (epoch + 1) % 10 == 0
        ):
            # Do evals when necessary
            # Calculate average losses
            train_loss_val = loss_dict['train_loss'] / len(train_loader.dataset)
            data_loss_val = loss_dict['data_loss'] / len(train_loader.dataset)
            f_loss_val = loss_dict['f_loss'] / len(train_loader.dataset)
            
            # Testing
            test_l2 = test_model(model, test_loader, rank)
            
            # Save best model
            # if test_l2 < best_test_l2:
            #     best_test_l2 = test_l2
            #     save_checkpoint(config['train']['save_dir'],
            #                   'best_model.pt',
            #                   model, optimizer)
            
            # Logging
            logging_str = (
                f'Epoch: {epoch}\t| train loss: {train_loss_val:.5f}\t|'
                f'data loss: {data_loss_val:.5f}\t|'
                f'f loss: {f_loss_val:.5f}\t|'
                f'test L2: {test_l2:.5f}'
            )
        
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}\t|{logging_str}')
            
        if use_tqdm:
            pbar.set_description(logging_str)
            
        if wandb and log:
            wandb.log({
                'train loss': train_loss_val,
                'data loss': data_loss_val,
                'f loss': f_loss_val,
                'test L2': test_l2,
                'epoch': epoch,
                'learning rate': optimizer.param_groups[0]['lr']
            })
    
    # Final test and save predictions
    print("Performing final test...")
    final_test_l2 = test_model(model, test_loader, rank)
    
    # Save final checkpoint
    # save_checkpoint(config['train']['save_dir'],
    #                config['train']['save_name'],
    #                model, optimizer)
    
    if wandb and log:
        run.finish()
    print(f'Training completed! Final test L2: {final_test_l2:.6f}')