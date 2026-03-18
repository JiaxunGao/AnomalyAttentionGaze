from pathlib import Path
import matplotlib.pyplot as plt
from torch import log
from tqdm import tqdm
import torch
import torch.nn as nn
import argparse
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from dataloader.jhmdb_loader import load_jhmdb_data, Jdata_generator, JConfig
from dataloader.shrec_loader import load_shrec_data, Sdata_generator, SConfig
from dataloader.booth_loader import load_booth_data, Booth_generator, OKN1Config
from dataloader.booth_full_loader import load_booth_datafull, Booth_generatorfull, FullConfig
from models.DDNet_Original import DDNet_Original as DDNet
from models.DDNet_Original_Detrend import DDNet_Original_Detrend as DDNetDetrend
from utils import makedir, bootstrap, balance_downsample
import sys
import time
import numpy as np
import logging
sys.path.insert(0, './pytorch-summary/torchsummary/')
from torchsummary import summary  # noqa

savedir = Path('experiments') / Path(str('2'))
makedir(savedir)
logging.basicConfig(filename=savedir/'train.log', level=logging.INFO)
history = {
    "train_loss": [],
    "test_loss": [],
    "test_acc": []
}
fold_results = []


def train(args, model, device, train_loader, val_loader, optimizer, epoch, criterion):
    train_loss = 0
    total = 0
    correct = 0
    for batch_idx, (data1, data2, target, ids) in enumerate(tqdm(train_loader)):
        model.train()
        # M,P shape (batch, 1200, 3, 2), handcrafted features shape (batch,19,6)
        M, P, target = data1.to(device), data2.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(M, P)

        loss = criterion(output, target)
        train_loss += loss.detach().item()
        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        f1 = f1_score(target.cpu().numpy(), pred.cpu().numpy(), average='binary')

        if batch_idx % args.log_interval == 0:
            msg = ('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data1), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            print(msg)
            print("Accuracy: {:.2f}%".format(100. * correct / total))
            logging.info(msg)
            if args.dry_run:
                break
        
            val_loss, val_acc, val_f1 = test(model, device, val_loader)
            if (val_loss <= 0.5 ) or (val_acc >= 72):
                break

    logging.info("Accuracy: {:.2f}%".format(100. * correct / total))
    history['train_loss'].append(train_loss)
    return train_loss, val_loss, val_acc, val_f1


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for _, (data1, data2, target, ids) in enumerate(test_loader):
            M, P, target = data1.to(device), data2.to(device), target.to(device)
            output = model(M, P)
            # sum up batch loss
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            # output shape (B,Class)
            # target_shape (B)
            # pred shape (B,1)
            correct += pred.eq(target.view_as(pred)).sum().item()
            f1 = f1_score(target.cpu().numpy(), pred.cpu().numpy(), average='binary')

    test_loss /= len(test_loader.dataset)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(correct / len(test_loader.dataset))
    msg = ('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%), F1 score: {:.2f}\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset),f1))
    print(msg)
    logging.info(msg)
    return test_loss, 100. * correct / len(test_loader.dataset), f1


def set_seed(seed):
    """Set seed for reproducibility."""
    np.random.seed(seed)  # Set seed for numpy
    torch.manual_seed(seed)  # Set seed for PyTorch on CPU
    torch.cuda.manual_seed(seed)  # Set seed for PyTorch on GPU
    torch.cuda.manual_seed_all(seed)  # Set seed for all GPUs


def create_model(C, device, args):

    model = DDNetDetrend(C.frame_l, C.joint_n, C.joint_d, C.feat_d, C.filters, C.class_num).to(device)
    #model = DDNet(C.frame_l, C.joint_n, C.joint_d, C.feat_d, C.filters, C.class_num).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=2e-4)
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=args.gamma, patience=5, cooldown=0.5, min_lr=5e-6, verbose=True)
    return model, optimizer, criterion, scheduler


def main():
    # Training settings
    set_seed(40)
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=8, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=64, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=30, metavar='N',
                        help='number of epochs to train (default: 199)')
    parser.add_argument('--lr', type=float, default=0.005, metavar='LR',
                        help='learning rate (default: 0.01)')
    parser.add_argument('--gamma', type=float, default=0.5, metavar='M',
                        help='Learning rate step gamma (default: 0.5)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--log-interval', type=int, default=2, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    parser.add_argument('--dataset', type=int, required=True, metavar='N',
                        help='0 for JHMDB, 1 for SHREC coarse, 2 for SHREC fine, 3 for OKN data')
    parser.add_argument('--model', action='store_true', default=False,
                        help='For Saving the current Model')
    parser.add_argument('--calc_time', action='store_true', default=False,
                        help='calc calc time per sample')
    args = parser.parse_args()
    logging.info(args)
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    device = torch.device("cuda" if use_cuda else "cpu")

    print("Device:", device)
    print("Use CUDA:", use_cuda)    

    kwargs = {'batch_size': args.batch_size}
    if use_cuda:
        kwargs.update({'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True},)

    # alias
    Config = None
    data_generator = None
    load_data = None
    clc_num = 0
    if args.dataset == 0:
        Config = JConfig()
        data_generator = Jdata_generator
        load_data = load_jhmdb_data
        clc_num = Config.clc_num
    elif args.dataset == 1:
        Config = SConfig()
        load_data = load_shrec_data
        clc_num = Config.class_coarse_num
        data_generator = Sdata_generator('coarse_label')
    elif args.dataset == 2:
        Config = SConfig()
        clc_num = Config.class_fine_num
        load_data = load_shrec_data
        data_generator = Sdata_generator('fine_label')

    elif args.dataset == 3:
        Config = OKN1Config()
        clc_num = Config.class_num
        load_data = load_booth_data
        data_generator = Booth_generator

    elif args.dataset == 4:
        Config = FullConfig()
        clc_num = Config.class_num
        load_data = load_booth_datafull
        data_generator = Booth_generatorfull
    else:
        print("Unsupported dataset!")
        sys.exit(1)

    C = Config
    Train, Test, le = load_data()
    X_0_train, X_1_train, Y_train, id_train = data_generator(Train, C, le)
    X_0_test, X_1_test, Y_test, id_test = data_generator(Test, C, le)

    print("Train data shape:", X_0_train.shape, X_1_train.shape, Y_train.shape)

    # Combine train and test data
    X_0 = np.concatenate((X_0_train, X_0_test), axis=0)
    X_1 = np.concatenate((X_1_train, X_1_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)
    ids = np.concatenate((id_train, id_test), axis=0)
    ids = ids.astype(int)

    X_0 = torch.from_numpy(X_0).type(torch.FloatTensor)
    X_1 = torch.from_numpy(X_1).type(torch.FloatTensor)
    Y = torch.from_numpy(Y).type(torch.LongTensor)
    ids = torch.from_numpy(ids).type(torch.LongTensor)

    k_folds = 5
    kf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)


    for fold, (train_idx, val_idx) in enumerate(kf.split(X_0,Y)):
        print(f'FOLD {fold+1}, starting with index {val_idx[0]}, {val_idx[1]}')
        print('----------------------------------------------')


        
        # Split data
        X_0_train, X_1_train, Y_train, ids_train = X_0[train_idx], X_1[train_idx], Y[train_idx], ids[train_idx]
        X_0_val, X_1_val, Y_val, ids_val = X_0[val_idx], X_1[val_idx], Y[val_idx], ids[val_idx]

        print("train ratio:", np.sum(Y_train.numpy()) / len(Y_train))
        print("val ratio:", np.sum(Y_val.numpy()) / len(Y_val))
        
        X_0_train, X_1_train, Y_train, ids_train = bootstrap(X_0_train, X_1_train, Y_train, ids_train)
        print("train ratio after bootstrap:", np.sum(Y_train.numpy()) / len(Y_train))
        X_0_val, X_1_val, Y_val, ids_val = bootstrap(X_0_val, X_1_val, Y_val, ids_val)

        trainset = torch.utils.data.TensorDataset(X_0_train, X_1_train, Y_train, ids_train)
        train_loader = torch.utils.data.DataLoader(trainset, **kwargs)
        valset = torch.utils.data.TensorDataset(X_0_val, X_1_val, Y_val, ids_val)
        val_loader = torch.utils.data.DataLoader(valset, batch_size=args.test_batch_size)
        
        model, optimizer, criterion, scheduler = create_model(C, device, args)
        
        for epoch in range(1, args.epochs + 1):
            train_loss, val_loss, val_acc, val_f1 = train(args, model, device, train_loader, val_loader, optimizer, epoch, criterion)
            scheduler.step(train_loss)
            if (val_loss <= 0.5 and epoch > 2) or (val_acc >= 72 and epoch > 2 ):
                break

            
        fold_results.append((val_loss, val_acc, val_f1))
    
    print("Fold results:")
    mean_loss = np.mean([res[0] for res in fold_results])
    mean_acc = np.mean([res[1] for res in fold_results])
    mean_f1 = np.mean([res[2] for res in fold_results])

    print(f"Mean loss: {mean_loss}, Mean accuracy: {mean_acc}, Mean F1: {mean_f1}")
    print([res[1] for res in fold_results])
    logging.info(f"Mean loss: {mean_loss}, Mean accuracy: {mean_acc}, Mean F1: {mean_f1}")


    if args.save_model:
        torch.save(model.state_dict(), str(savedir/"model.pt"))



if __name__ == '__main__':
    main()
