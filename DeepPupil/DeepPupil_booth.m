clear;
clc;


% Define paths
root = 'Z:/CAMERA Booth Data/Booth';
result_root = 'Z:/Eye_movement';
hc_add = '../dataset/hc_okn_id.txt';
pd_add = '../dataset/pd_okn_id.txt';
load('DeepPupilNet.mat');

hc_id = readlines(hc_add);
pd_id = readlines(pd_add);
okn_id = [pd_id(38:end)];

discarded_subject = ["19091", "07755", "07640","17434", "27123", "29377", "29570"];
% 19091; OKN task not complete
% 17434; OKN task not complete
% 07755; blinks too many times once per second
% 07640; blinks too many times once per second
% 27123; too many frames cannot detect face (video 2) tobe fixed in the future
% 33927; too many frames cannot detect face (video 2) tobe fixed in the future
% 29377; Wearing glasses. Light reflection on the glasses
% 29570; Wearing glasses. Light reflection on the glasses

abnormal_subject = [];


okn_id(ismember(okn_id, discarded_subject)) = [];

for i = 1:length(okn_id)
    id = okn_id(i);
    fprintf('Processing %s\n', id);
    result_dir = fullfile(result_root, id);
    
    % Construct address path
    address = fullfile(root, id);
    sub_dirs = dir(address);
    sub_dirs = sub_dirs([sub_dirs.isdir] & ~startsWith({sub_dirs.name}, '.'));
    
    if length(sub_dirs) == 1
        address = fullfile(address, sub_dirs(1).name);
    else
        address = fullfile(address, sub_dirs(2).name);
    end

    target_folder = fullfile(address, 'eye_movement', 'okn');
    mp4_files = dir(fullfile(target_folder, '*.mp4'));
        
    if isempty(mp4_files)
        fprintf('No mp4 files found in %s\n', target_folder);
        continue;
    end

    for j = 1:length(mp4_files)
        video_name = mp4_files(j).name;

        disp(video_name);

        video_path = fullfile(target_folder, video_name);
        result_dir = fullfile(result_root, id, video_name(1:end-4));
        if ~exist(result_dir, 'dir'), mkdir(result_dir); end

        video = VideoReader(video_path);
        numFrames = floor(video.Duration * video.FrameRate);
        pupil_coords = zeros(numFrames, 4);
        empty_frame = 0;

        frameIndex = 1;

        while hasFrame(video)

            Im = readFrame(video);
            
            [Coords, bboxes] = eye_localization(Im, net);

            if any(Coords == 0)
                fprintf('Face not found in video %s, frame %d\n', video_name, frameIndex);
                %repeat the coords to be the same as the previous frame
                if frameIndex == 1
                    Coords = [960, 540, 960, 540];
                else
                    Coords = pupil_coords(frameIndex - 1, :);
                end

                empty_frame = empty_frame + 1;
            end

            pupil_coords(frameIndex, :) = Coords;
            frameIndex = frameIndex + 1;
        end

        if empty_frame > 120
            %add video to abnormal list
            abnormal_subject = [abnormal_subject; id+"/"+video_name];
        end

        pupil_coords = pupil_coords(any(pupil_coords, 2), :);

        pupil_coords_table = array2table(pupil_coords, ...
            'VariableNames', {'Eye1_X', 'Eye1_Y', 'Eye2_X', 'Eye2_Y'});
        writetable(pupil_coords_table, fullfile(result_dir, 'pupil_coordinates.csv'));


    end

end