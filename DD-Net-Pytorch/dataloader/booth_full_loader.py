import numpy as np
from sklearn import preprocessing
import pickle
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.insert(0, '..')
from utils import *  # noqa
current_file_dirpath = Path(__file__).parent.absolute()


def load_booth_datafull(
        train_path=current_file_dirpath / Path("../data/BOOTH/Train_OKN12.pkl"),
        test_path=current_file_dirpath / Path("../data/BOOTH/Test_OKN12.pkl"),
):
    Train = pickle.load(open(train_path, "rb"))
    Test = pickle.load(open(test_path, "rb"))
    print("Loading BOOTH detrend Dataset")
    dummy = None  # return a dummy to provide a similar interface with JHMDB one
    return Train, Test, dummy


class FullConfig():
    def __init__(self):
        self.frame_l = 1200  # the length of frames
        self.joint_n = 6  # the number of joints
        self.joint_d = 2  # the dimension of joints
        self.class_num = 2
        self.feat_d = 15 #jcd dimension joint_n * (joint_n - 1) / 2
        self.filters = 64


def Booth_generatorfull(T, C, le=None):

    X_0 = []
    X_1 = []
    Y = []
    for i in tqdm(range(len(T['eye']))):
        p = np.copy(T['eye'][i].reshape([-1, 12, 2]))
        # p.shape (frame,joint_num,joint_coords_dims)
        p = zoom(p, target_l=C.frame_l,
                    joints_num=C.joint_n, joints_dim=C.joint_d)
        # p.shape (target_frame,joint_num,joint_coords_dims)
        # label = np.zeros(C.clc_num)
        # label[labels[i]] = 1
        label = T['label'][i] 
        # M.shape (target_frame,(joint_num - 1) * joint_num / 2)
        M = get_CG(p, C)

        X_0.append(M)
        X_1.append(p)
        Y.append(label)

    X_0 = np.stack(X_0)
    X_1 = np.stack(X_1)
    Y = np.stack(Y)
    return X_0, X_1, Y


if __name__ == '__main__':
    Train, Test, _ = load_booth_datafull()
    C = FullConfig()
    X_0, X_1, Y = Booth_generatorfull(Train, C)
    print(Y)
    print("X_0.shape", X_0.shape)
    print("X_1.shape", X_1.shape)
