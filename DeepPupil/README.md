# Modified DeepPupil Net 

--------------------------------------------

<img src = "https://github.com/npoul/npoul.github.io/blob/master/images/Precise%20Localizations.png">


## Introduction

This is the modified implementation for paper "DeepPupilNet: An Accurate Pupil Detection Network for Real-World Environments" by N. Poularakis, A. Roussos, and T. Theoharis. The original implementation can be found https://github.com/npoul/DeepPupilNet/tree/main  \newline

Updates: \newline
1. Replace the original Viola-Jones model with the mtcnn face detection model (Viola-Jones method can't detect face with beard). \newline
2. Eye region is cropped using face landmarks instead of fixed size. \newline

## Network Architecture

<img src = "https://github.com/npoul/npoul.github.io/blob/master/images/DeepEye.png">

## Usage

This sample code tests the DeepPupilNet eye center localizer, which was trained on MUCT, BioID and Gi4E face databases. This script requires the Deep Learning Toolbox. Tested on Matlab 2024a

            
