import numpy as np
from sklearn import preprocessing
import pickle
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.insert(0, '..')
from utils import *  # noqa
current_file_dirpath = Path(__file__).parent.absolute()


def load_booth_data(
        train_path=current_file_dirpath / Path("../data/BOOTH/Train_task1_refined.pkl"),
        test_path=current_file_dirpath / Path("../data/BOOTH/Test_task1_refined.pkl"),
):
    Train = pickle.load(open(train_path, "rb"))
    Test = pickle.load(open(test_path, "rb"))
    print("Loading BOOTH task 1 Dataset")
    dummy = None  # return a dummy to provide a similar interface with JHMDB one
    return Train, Test, dummy


class OKN1Config():
    def __init__(self):
        self.frame_l = 1200  # the length of frames
        self.joint_n = 3  # the number of joints: gaze, left pupil, right pupil
        self.joint_d = 2  # the dimension of joints
        self.class_num = 2
        self.feat_d = 3 #jcd dimension joint_n * (joint_n - 1) / 2
        self.filters = 64


def Booth_generator(T, C, le=None):

    X_0 = []
    X_1 = []
    Y = []
    ids = []
    for i in tqdm(range(len(T['eye']))):
        p = np.copy(T['eye'][i].reshape([-1, 3, 2]))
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
        ids.append(T['id'][i])

    X_0 = np.stack(X_0)
    X_1 = np.stack(X_1)
    Y = np.stack(Y)
    ids = np.stack(ids)
    return X_0, X_1, Y, ids


if __name__ == '__main__':
    Train, Test, _ = load_booth_data()
    C = OKN1Config()
    X_0, X_1, Y, ids = Booth_generator(Train, C)
    print(Y)
    print("X_0.shape", X_0.shape)
    print("X_1.shape", X_1.shape)
