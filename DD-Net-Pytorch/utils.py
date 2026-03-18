#! /usr/bin/env python
#! coding:utf-8

import scipy.ndimage.interpolation as inter
from scipy.spatial.distance import cdist
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pathlib
import copy
from scipy.signal import medfilt
from scipy.signal import butter, filtfilt
from sklearn.utils import resample
import matplotlib.pyplot as plt
# Temple resizing function
# interpolate l frames to target_l frames

def remove_trend(sequence): #takes input of datafrme column

    fs = 60 
    nyquist = 0.5 * fs
    cutoff_freq = 0.5  

    normal_cutoff = cutoff_freq / nyquist

    order = 4

    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    smoothed_x_sequence = filtfilt(b, a, sequence)
    return sequence-smoothed_x_sequence


def butter_smooth(sequence): #takes input of datafrme column

    fs = 60 
    nyquist = 0.5 * fs
    cutoff_freq = 5

    normal_cutoff = cutoff_freq / nyquist

    order = 4

    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    smoothed_x_sequence = filtfilt(b, a, sequence)
    return smoothed_x_sequence


def zoom(p, target_l=64, joints_num=25, joints_dim=3): #interpolate the input times series to target_l
    p_copy = copy.deepcopy(p)
    l = p_copy.shape[0]
    p_new = np.empty([target_l, joints_num, joints_dim])
    for m in range(joints_num):
        for n in range(joints_dim):
            #p_copy[:, m, n] = medfilt(p_copy[:, m, n], 3) #median filter or butterworth filter
            p_copy[:, m, n] = butter_smooth(p_copy[:, m, n])
            #p_copy[:, m, n] = remove_trend(p_copy[:, m, n])
            p_new[:, m, n] = inter.zoom(p_copy[:, m, n], target_l/l)[:target_l]
    return p_new


# Calculate JCD feature
def norm_scale(x):
    return (x-np.mean(x))/np.mean(x)


def get_CG(p, C): #get the JCD feature
    M = []
    # upper triangle index with offset 1, which means upper triangle without diagonal
    iu = np.triu_indices(C.joint_n, 1, C.joint_n)
    for f in range(C.frame_l):
        # iterate all frames, calc all frame's JCD Matrix
        # p[f].shape (15,2)
        d_m = cdist(p[f], p[f], 'euclidean')
        d_m = d_m[iu]
        # the upper triangle of Matrix and then flattned to a vector. Shape(105)
        M.append(d_m)
    M = np.stack(M)
    M = norm_scale(M)  # normalize
    return M


def poses_diff(x):
    _, H, W, _ = x.shape

    # x.shape (batch,channel,joint_num,joint_dim)
    x = x[:, 1:, ...] - x[:, :-1, ...]

    # x.shape (batch,joint_dim,channel,joint_num)
    x = x.permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(H, W),
                      align_corners=False, mode='bilinear')
    x = x.permute(0, 2, 3, 1)
    # x.shape (batch,channel,joint_num,joint_dim)
    return x


def poses_motion(P):
    # different from the original version
    # TODO: check the funtion, make sure it's right
    P_diff_slow = poses_diff(P)
    P_diff_slow = torch.flatten(P_diff_slow, start_dim=2)
    P_fast = P[:, ::2, :, :]
    P_diff_fast = poses_diff(P_fast)
    P_diff_fast = torch.flatten(P_diff_fast, start_dim=2)
    # return (B,target_l,joint_d * joint_n) , (B,target_l/2,joint_d * joint_n)
    return P_diff_slow, P_diff_fast


def two_scale(P):
    P_full = torch.flatten(P, start_dim=2)
    P_fast = P[:, ::2, :, :]
    P_fast = torch.flatten(P_fast, start_dim=2)
    return P_full, P_fast

def original_and_detrend(P):
    P_original = torch.flatten(P, start_dim=2)
    
    P_numpy = P_original.cpu().numpy()
    #print("P_numpy shape: "+str(P_numpy.shape))
    P_detrended = np.zeros(P_numpy.shape)
    P_normalized = np.zeros(P_numpy.shape)
    for i in range(P_numpy.shape[0]):
        for j in range(P_numpy.shape[2]):

            P_detrended[i,:,j] = remove_trend(P_numpy[i,:,j])
            P_detrended[i,:,j] = (P_detrended[i,:,j] - P_detrended[i,:,j].mean())/P_detrended[i,:,j].std()
            P_normalized[i,:,j] = (P_numpy[i,:,j] - P_numpy[i,:,j].mean())/P_numpy[i,:,j].std()

            '''
            os.makedirs('detrended_plots', exist_ok=True)
            if j % 2 == 0 and i == 1:
                plt.figure(figsize=(100,50))
                plt.plot(P_numpy[i,:,j], label='Original')
                save_path = 'detrended_plots/original_'+str(i)+'_'+str(j)+'.png'
                #save plot
                plt.savefig(save_path)
                plt.close()
                plt.figure(figsize=(100,50))
                plt.plot(P_detrended[i,:,j], label='Detrended')
                save_path = 'detrended_plots/detrended_'+str(i)+'_'+str(j)+'.png'
                #save plot
                plt.savefig(save_path)
                plt.close()''' 
            
    #replace first quatery of the data with 0
    #P_detrended[:,0:300,:] = 0
    #P_normalized[:,0:300,:] = 0
    P_detrended = torch.from_numpy(P_detrended).type('torch.FloatTensor').to(P.device)
    P_normalized = torch.from_numpy(P_normalized).type('torch.FloatTensor').to(P.device)

    return P_normalized, P_detrended


def bootstrap(X_0, X_1, Y, ids):
    combined_data = list(zip(X_0, X_1, Y, ids))
    combined_majority = [sample for sample in combined_data if sample[2] == 1]
    combined_minority = [sample for sample in combined_data if sample[2] == 0]

    # Apply bootstrap sampling to balance the dataset
    combined_minority_upsampled = resample(combined_minority,
                                        replace=True,     
                                        n_samples=len(combined_majority),  
                                        random_state=42) 
    
    combined_upsampled = combined_majority + combined_minority_upsampled
    np.random.shuffle(combined_upsampled)
    X_0_upsampled, X_1_upsampled, Y_upsampled, ids_upsampled = zip(*combined_upsampled)
    #back to tensor
    X_0_upsampled = torch.stack(X_0_upsampled)
    X_1_upsampled = torch.stack(X_1_upsampled)
    Y_upsampled = torch.stack(Y_upsampled)
    ids_upsampled = torch.stack(ids_upsampled)
    return X_0_upsampled, X_1_upsampled, Y_upsampled, ids_upsampled


def balance_downsample(X_0, X_1, Y):
    combined_data = list(zip(X_0, X_1, Y))
    combined_majority = [sample for sample in combined_data if sample[2] == 1]
    combined_minority = [sample for sample in combined_data if sample[2] == 0]

    combined_majority_downsampled = resample(combined_majority,
                                        replace=False,     
                                        n_samples=len(combined_minority),  
                                        random_state=42) 
    
    combined_downsampled = combined_majority_downsampled + combined_minority
    np.random.shuffle(combined_downsampled)
    X_0_downsampled, X_1_downsampled, Y_downsampled = zip(*combined_downsampled)
    #back to tensor
    X_0_downsampled = torch.stack(X_0_downsampled)
    X_1_downsampled = torch.stack(X_1_downsampled)
    Y_downsampled = torch.stack(Y_downsampled)
    return X_0_downsampled, X_1_downsampled, Y_downsampled


def makedir(path):
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)
