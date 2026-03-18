
output = "noface";
output1 = "morethanoneface";
if ~exist('noface', 'dir')
    mkdir('noface');
end
if ~exist('morethanoneface', 'dir')
    mkdir('morethanoneface');
end

%detector = mtcnn.Detector("UseGPU", true, "UseDagNet", true, "ConfidenceThresholds" , [0.4 0.5 0.6]);
faceDetector = vision.CascadeObjectDetector('EyePairBig');

videoFile = 'Z:/CAMERA Booth Data/Booth/19015/20230627/eye_movement/okn/OKN_Video2.mp4'; % Specify the path to your video file

% Create a VideoReader object to read the video
video = VideoReader(videoFile);
numFrames = floor(video.Duration * video.FrameRate);

frameIndex = 1;

while hasFrame(video)
    Img = readFrame(video);
    %[bboxes, scores, landmarks] = detector.detect(Img);
    bboxes = step(faceDetector, Img);

    if isempty(bboxes)
        fprintf('Face not found in frame %d\n', frameIndex);
        %save the frame to output folder where face is not found
        imwrite(Img, fullfile('noface', sprintf('frame_%d.jpg', frameIndex)));

    end

    if numel(bboxes) > 1
        fprintf('More than one face found in frame %d\n', frameIndex);
        %save the frame to output folder where more than one face is found
        imwrite(Img, fullfile('morethanoneface', sprintf('frame_%d.jpg', frameIndex)));
    end
    frameIndex = frameIndex + 1;
end



