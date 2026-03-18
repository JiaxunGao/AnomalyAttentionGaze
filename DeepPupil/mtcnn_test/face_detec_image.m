    
img_add = "morethanoneface/frame_300.jpg";
Img = imread(img_add);

%normalize the image
%Img = im2double(Img);
%detector = mtcnn.Detector("UseGPU", true, "UseDagNet", true, "ConfidenceThresholds" , [0.4, 0.5, 0.6]);
%[bboxes, scores, landmarks] = detector.detect(Img);

faceDetector = vision.CascadeObjectDetector('EyePairBig' );
bboxes = step(faceDetector, Img);

imshow(Img);
disp(bboxes);

if isempty(bboxes)
    fprintf('Face not found in frame \n');
    %save the frame to output folder where face is not found
else
    for i = 1:size(bboxes, 1)
        bbox = bboxes(i, :);
        %plot the bounding box
        rectangle('Position', bbox, 'EdgeColor', 'r', 'LineWidth', 2);
        %show the image
    end
end

