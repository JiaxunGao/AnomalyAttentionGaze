import sys
sys.path.insert(0,'yolo_head')
from yolo_head.detect import det_head
import pandas as pd
import cv2
import re
import os
from tqdm import tqdm
from mmdet.apis import init_detector
from mmdet.datasets.pipelines import Compose
import torch
from mmcv.parallel import collate, scatter
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

def load_datas(data, test_pipeline, datas):
    datas.append(test_pipeline(data))

def delete_files_in_folder(folder_path):
    if not os.path.exists(folder_path):
        print(f"Folder '{folder_path}' does not exist")
        return

    files = os.listdir(folder_path)

    for file in files:
        file_path = os.path.join(folder_path, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
            #print(f"del_file: {file_path}")
        elif os.path.isdir(file_path):
            delete_files_in_folder(file_path)

def infer(datas,model,clip,i, batch_size):
    datas = sorted(datas, key=lambda x:x['img_metas'].data['filename']) 
    datas = collate(datas, samples_per_gpu=batch_size) 
    datas['img_metas'] = datas['img_metas'].data
    datas['img'] = datas['img'].data
    datas = scatter(datas, ["cuda:0"])[0]
    with torch.no_grad():
        (det_bboxes, det_labels), det_gazes = model(
                return_loss=False,
                rescale=True,
                format=False,# 返回的bbox既包含face_bboxes也包含head_bboxes
                **datas)    # 返回的bbox格式是[x1,y1,x2,y2],根据return_loss函数来判断是forward_train还是forward_test.
    gaze_dim = det_gazes['gaze_score'].size(1)
    det_fusion_gaze = det_gazes['gaze_score'].view((det_gazes['gaze_score'].shape[0], 1, gaze_dim))
    clip['gaze_p'+str(i)].append(det_fusion_gaze.cpu().numpy()) 



def gaze_extraction(target_address):
    frame_id = 0
    person_num = 0
    video_clip=None
    video_clip_set = []
    vid_len = len(os.listdir('frames'))
    output = cv2.VideoWriter(os.path.join(target_address, "gaze.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, (1920, 1080))
    df = pd.DataFrame(columns=['frame_id','gaze_x','gaze_y','gaze_z'])

    while frame_id < vid_len:
        frame = cv2.imread('frames/%d.jpg' % frame_id)
        w,h,c = frame.shape
        txt_path = 'result/labels/%d.txt' % frame_id
        f = open(txt_path, 'r')

        face_bbox = []
        for line in f.readlines():
            line = line.strip()
            line = line.split(' ')
            for i in range(len(line)):
                line[i] = eval(line[i])

            if line[0]==1:
                face_bbox.append([(line[1]),(line[2]),(line[3]),(line[4])])
        f.close()

        if face_bbox is not None:
            face_bbox = sorted(face_bbox, key= lambda x :x[0])
            cur_person_num = len(face_bbox)
        else:
            cur_person_num = 0
        if cur_person_num != person_num :
            if video_clip==None:
                video_clip={'frame_id': [], 'person_num': cur_person_num}
                video_clip['frame_id'].append(frame_id)
                for i in range(cur_person_num):
                    video_clip['p'+str(i)]=[face_bbox[i]]
            else:
                video_clip_set.append(video_clip)
                video_clip={'frame_id': [], 'person_num': cur_person_num}
                video_clip['frame_id'].append(frame_id)
                for i in range(cur_person_num):
                    video_clip['p'+str(i)]=[face_bbox[i]]
        else:
            video_clip['frame_id'].append(frame_id)
            for i in range(cur_person_num):
                    video_clip['p'+str(i)].append(face_bbox[i])
        person_num = cur_person_num
        frame_id += 1
    video_clip_set.append(video_clip)
    max_len = 100
    for clip in video_clip_set:
        frames = clip['frame_id']
        person_num = clip['person_num']
        for i in range(person_num):
            head_bboxes = clip['p'+str(i)]
            clip['gaze_p'+str(i)] = []
            datas = []
            for j,frame in enumerate(frames):
                cur_img = cv2.imread("frames/"+str(frame)+".jpg")
                w,h,_ = cur_img.shape
                for xy in head_bboxes[j]:
                    xy = int(xy)
                head_center = [int(head_bboxes[j][1]+head_bboxes[j][3])//2,int(head_bboxes[j][0]+head_bboxes[j][2])//2]
                l = int(max(head_bboxes[j][3]-head_bboxes[j][1],head_bboxes[j][2]-head_bboxes[j][0])*0.8)
                head_crop = cur_img[max(0,head_center[0]-l):min(head_center[0]+l,w),max(0,head_center[1]-l):min(head_center[1]+l,h),:]
                w_n,h_n,_ = head_crop.shape
                cur_data = dict(filename=j,ori_filename=111,img=head_crop,img_shape=(w_n,h_n,3),ori_shape=(2*l,2*l,3),img_fields=['img'])
                load_datas(cur_data,test_pipeline,datas)
                if len(datas)>max_len or j==(len(frames)-1):
                    infer(datas,model,clip,i,len(frames))
                    datas = []
                    if j==(len(frames)-1):
                        clip['gaze_p'+str(i)] = np.concatenate(clip['gaze_p'+str(i)],axis=0)

    for vid_clip in video_clip_set:
        for i,frame_id in enumerate(vid_clip['frame_id']):  
            cur_img = cv2.imread("frames/"+str(vid_clip['frame_id'][i])+".jpg")
            for j in range(vid_clip['person_num']):  
                gaze = vid_clip['gaze_p'+str(j)][i][0]
                gaze_x = gaze[0]
                gaze_y = gaze[1]
                gaze_z = gaze[2]
                df.loc[len(df)] = [frame_id,gaze_x,gaze_y,gaze_z]
                head_bboxes = vid_clip['p'+str(j)][i]
                for xy in head_bboxes:
                    xy = int(xy)
                head_center = [int(head_bboxes[1]+head_bboxes[3])//2,int(head_bboxes[0]+head_bboxes[2])//2]
                l = int(max(head_bboxes[3]-head_bboxes[1],head_bboxes[2]-head_bboxes[0])*1)
                gaze_len = l*1.0
                thick = max(5,int(l*0.01))
                cv2.arrowedLine(cur_img,(head_center[1],head_center[0]),
                            (int(head_center[1]-gaze_len*gaze[0]),int(head_center[0]-gaze_len*gaze[1])),
                            (230,253,11),thickness=thick)
            output.write(cur_img)
    output.release()
    df.to_csv(os.path.join(target_address, "gaze.csv"), index=False)
    plt.figure(figsize=(192, 108))
    plt.plot(df['frame_id'], (df['gaze_x']**2 + df['gaze_y']**2)**0.5, 'o-', label='sqrt(x^2 + y^2)')
    plt.plot(df['frame_id'], df['gaze_x'], 'o-', label='x coordinates')
    plt.plot(df['frame_id'], df['gaze_y'], 'o-', label='y coordinates')

    plt.title('Gaze x coordinates', fontsize="100")
    plt.xlabel('Frame ID', fontsize="100")
    #plt.ylabel('X')
    plt.grid(True)
    plt.legend(fontsize="100")
    #adjust size of legend
    #save the plot
    plt.savefig(os.path.join(target_address, "gaze_history.png"))
    plt.close()







root = r"Z:\CAMERA Booth Data\Booth"
result_root = r'Z:/Eye_movement'
video_pattern = r'OKN_Video\d+.mp4$'
model = init_detector(
        r'F:\Projects\eye_tracking\MCGaze\configs\multiclue_gaze\multiclue_gaze_r50_l2cs.py',
        'multiclue_gaze_r50_l2cs.pth',
        device="cuda:0",
        cfg_options=None,)
cfg = model.cfg
#print(cfg.data.test.pipeline[1:])
test_pipeline = Compose(cfg.data.test.pipeline[1:])

#read txt file
hc_id = open(r"F:\Projects\eye_tracking\dataset\hc_okn_id.txt", "r")
hc_id = hc_id.read().split("\n")
pd_id = open(r"F:\Projects\eye_tracking\dataset\pd_okn_id.txt", "r")
pd_id = pd_id.read().split("\n")
okn_id = hc_id + pd_id
#remove empty strings
discarded_subject = ["19091", "07755", "07640" ,"17434", "27123", "29377", "29570"]

okn_id = [id for id in okn_id if id not in discarded_subject]
okn_id = okn_id[48:]
okn_id = okn_id[70:]
total = len(okn_id)
progress_bar = tqdm(total=total, desc="Processing")


#iterate through the files
for id in okn_id:
    print(id)
    address = os.path.join(root, id)
    address = os.path.join(address, os.listdir(address)[0]) if len(os.listdir(address)) == 1 else os.path.join(address, os.listdir(address)[1])
    target_folder = os.path.join(address, "eye_movement", "okn") #okn folder
    try:
        mp4_files = [file for file in os.listdir(target_folder) if re.match(video_pattern, file)]
    except:
        address = os.path.join(root, id)
        address = os.path.join(address, os.listdir(address)[2])
        target_folder = os.path.join(address, "eye_movement", "okn")
        mp4_files = [file for file in os.listdir(target_folder) if re.match(video_pattern, file)]

    for video in mp4_files:

        #clear cache for gpu
        torch.cuda.empty_cache()
        #make folder for each video
        foler_name = video.split(".")[0]

        video_folder = os.path.join(target_folder, "gaze_"+video.split(".")[0])
        result_folder = os.path.join(result_root, id, foler_name)
        os.makedirs(result_folder, exist_ok=True)

        #check if the video foler has gaze.mp4 file
        if os.path.exists(os.path.join(video_folder, "gaze.mp4")):
            #copy the gaze.mp4 file to the target root file
            os.system(f'copy "{os.path.join(video_folder, "gaze.mp4")}" "{os.path.join(result_folder, "gaze.mp4")}"')
            os.system(f'copy "{os.path.join(video_folder, "gaze_history.png")}" "{os.path.join(result_folder, "gaze_history.png")}"')
            os.system(f'copy "{os.path.join(video_folder, "gaze.csv")}" "{os.path.join(result_folder, "gaze.csv")}"')
            continue

        cap = cv2.VideoCapture(os.path.join(target_folder, video))

        delete_files_in_folder("result/labels/")
        delete_files_in_folder("frames/")
        delete_files_in_folder("new_frames/")

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if ret:
                cv2.imwrite('frames/%d.jpg' % frame_id, frame)
                frame_id += 1
            else:
                break
        imgset = 'frames/*.jpg'
        det_head(imgset)
        gaze_extraction(result_folder)
            
    progress_bar.update(1)


progress_bar.close()
