import yaml
from argparse import ArgumentParser
import numpy as np
import random
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from models import FNO1d
from train_utils.train_1d import train_1d_operator
from train_utils import Adam
from train_utils.datasets import MatReader

class Burgers(Dataset):
    def __init__(self, datapath, nx=8192, sub=8, train=True):
        super(Burgers, self).__init__()
        
        self.nx = nx
        self.sub = sub
        self.train = train
        
        reader = MatReader(datapath)
        x_data = reader.read_field('a')[:, ::sub]
        y_data = reader.read_field('u')[:, ::sub]
        
        # Split data: first 800 for training, last 200 for testing
        if train:
            self.x_data = x_data[:800, :]
            self.y_data = y_data[:800, :]
        else:
            self.x_data = x_data[-200:, :]
            self.y_data = y_data[-200:, :]
        
        num_data, size_x = self.x_data.shape

        self.x_data = self.x_data[:, :, None]  # Add a channel dimension
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float).reshape(1, size_x, 1).repeat([num_data, 1, 1])
        self.x_data = torch.cat([self.x_data, gridx], dim=-1)
        
    def __len__(self):
        return len(self.x_data)
        
    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

def train(args, config):
    # Set random seed
    seed = 1020
    print(f'Random seed: {seed}')
    torch.manual_seed(seed)
    
    # Setup device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Create datasets and dataloaders
    train_dataset = Burgers(config['data']['datapath'],
                           nx=config['data']['nx'],
                           sub=config['data']['sub'],
                           train=True)
    
    test_dataset = Burgers(config['data']['datapath'],
                          nx=config['data']['nx'],
                          sub=config['data']['sub'],
                          train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=config['train']['batchsize'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=200, shuffle=False)
    
    # Initialize model
    model = FNO1d(modes=config['model']['modes'],
                  width=config['model']['width'],
                  layers=config['model']['layers'],
                  fc_dim=config['model']['fc_dim'],
                  act=config['model']['act'],
                  spectral_conv_init_rescaler=config['model']['spectral_conv_weight_rescaler']).to(device)
    
    # Load checkpoint if specified
    if 'ckpt' in config['train']:
        ckpt_path = config['train']['ckpt']
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt['model'])
        print('Weights loaded from %s' % ckpt_path)
    
    # Setup optimizer and scheduler
    optimizer = Adam(
        [
            # Implementing muTransfer: Set specific learning rate for SpectralConv
            {'params': model.sp_convs.parameters(), 
            'lr': float(config['train']['base_lr']) * config['model']['spectral_conv_weight_rescaler']},
            # Global group for all parameters not explicitly listed above
            {'params': list(set(model.parameters()) - set(model.sp_convs.parameters()))}
        ],
        betas=(0.9, 0.999),
        lr=float(config['train']['base_lr'])
    )


    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=config['train']['step_size'],
                                                gamma=config['train']['scheduler_gamma'])
    
    # Train model
    train_1d_operator(model,
                     train_loader,
                     test_loader,
                     optimizer, scheduler,
                     config, rank=0, log=args.log,
                     project=config['log']['project'],
                     group=config['log']['group'])

if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    parser = ArgumentParser(description='Basic parser')
    parser.add_argument('--config_path', type=str, help='Path to the configuration file')
    parser.add_argument('--log', action='store_true', help='Turn on wandb logging')
    args = parser.parse_args()

    # Load config
    with open(args.config_path, 'r') as stream:
        config = yaml.load(stream, yaml.FullLoader)

    train(args, config)