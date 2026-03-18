# %%
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import logging
import argparse

import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from dataloader.jhmdb_loader import load_jhmdb_data, Jdata_generator, JConfig
from dataloader.shrec_loader import load_shrec_data, Sdata_generator, SConfig
from dataloader.booth_loader import load_booth_data, Booth_generator, OKN1Config
from dataloader.booth_full_loader import load_booth_datafull, Booth_generatorfull, FullConfig
from utils import makedir, bootstrap, balance_downsample

savedir = Path('experiments_LSTM') / Path("1")
makedir(savedir)
logging.basicConfig(filename=savedir/'train.log', level=logging.INFO)

# %%
class SequenceModel(nn.Module):
  def __init__(self, n_features, n_classes, n_hidden=256, n_layers=1):
    super().__init__()

    self.lstm = nn.LSTM(
        input_size = n_features,
        hidden_size = n_hidden,
        batch_first = True,
        num_layers = n_layers, # Stack LSTMs
        dropout = 0.2  # This model works on a lot of regularisation
    )

    self.classifier = nn.Linear(n_hidden, n_classes)

  def forward(self, x):
    self.lstm.flatten_parameters()  # For distrubuted training

    _, (hidden, _) = self.lstm(x)
    out = hidden[-1] 

    return self.classifier(out)

# %%
def train(args, model, device, train_loader, optimizer, epoch, criterion):
    model.train()
    train_loss = 0
    total = 0
    correct = 0
    for batch_idx, (data, target) in enumerate(tqdm(train_loader)):

        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        
        loss = criterion(output, target)

        train_loss += loss.detach().item()
        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        if batch_idx % args.log_interval == 0:
            msg = ('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}\t Accuracy: {:.6f}%'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item(), 100. * correct / total))
            print(msg)
            logging.info(msg)
    
    return train_loss / len(train_loader.dataset), 100. * correct / total

def validate(args, model, device, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss(reduction='sum')

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            print(output)

            test_loss += criterion(output, target).item()

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / total

    msg = ('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.6f}%)\n'.format(
        test_loss, correct, total, accuracy))
    print(msg)
    logging.info(msg)

    return test_loss, accuracy


# %%
def main():
    parser = argparse.ArgumentParser(description='LSTM Sequence Model Training')
    parser.add_argument('--batch-size', type=int, default=8, help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=64, help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train (default: 20)')
    parser.add_argument('--lr', type=float, default=0.005, help='learning rate (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False, help='For saving the current model')
    parser.add_argument('--save-dir', type=str, default='experiments_LSTM', help='Directory to save the model and logs')
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    kwargs = {'batch_size': args.batch_size}
    if use_cuda:
        kwargs.update({'num_workers': 1,
                        'pin_memory': True,
                        'shuffle': True},)

    torch.manual_seed(args.seed)

    Config = OKN1Config()
    clc_num = Config.class_num
    load_data = load_booth_data
    data_generator = Booth_generator

    C = Config
    Train, Test, le = load_data()
    X_0, X_1, Y = data_generator(Train, C, le)
    X_0 = torch.from_numpy(X_0).type('torch.FloatTensor')
    X_1 = torch.from_numpy(X_1).type('torch.FloatTensor')
    Y = torch.from_numpy(Y).type('torch.LongTensor')

    X_0, X_1, Y = bootstrap(X_0, X_1, Y)
    X_1 = X_1.reshape(-1, 1200, 6)

    X_0_t, X_1_t, Y_t = data_generator(Test, C, le)
    X_0_t = torch.from_numpy(X_0_t).type('torch.FloatTensor')
    X_1_t = torch.from_numpy(X_1_t).type('torch.FloatTensor')
    Y_t = torch.from_numpy(Y_t).type('torch.LongTensor')
    X_1_t = X_1_t.reshape(-1, 1200, 6)

    print( X_1.shape, X_1_t.shape)
    print(X_1)


    trainset = torch.utils.data.TensorDataset(X_1, Y)
    train_loader = torch.utils.data.DataLoader(trainset, **kwargs)

    testset = torch.utils.data.TensorDataset(X_1_t, Y_t)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=args.test_batch_size)

    model = SequenceModel(n_features=6, n_classes=2).to(device)  # Example parameters
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, 'min')

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train(args, model, device, train_loader, optimizer, epoch, criterion)
        test_loss, test_accuracy = validate(args, model, device, test_loader, criterion)
        scheduler.step(test_loss)

        history = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        }

        with open(savedir/'history.log', 'a') as f:
            f.write(str(history) + '\n')

        if args.save_model:
            torch.save(model.state_dict(), savedir/'model.pth')

if __name__ == '__main__':
    main()




