[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Hr9UEGX0)
# CS373-2025-Image-Processing-Assignment
In this assignment, you will write a Python code pipeline to automatically detect all the road signs in the given images. This is an individual assignment, so every student has to submit this assignment! This assignment is worth 15 marks.

We have provided you with some road sign images for testing your pipeline (you can find the images in the `Images/easy` folder).
- Your pipeline should be able to detect all the signs in the image labelled with easy-level (5 images).
- For extension, try images labelled as hard-level images in the `Images/hard` folder.
- Write a short reflective report about your extension. (Using Latex/Word)

Note: The main component of the assignment (“CS373_sign_detection.py”) must not use any non-built-in Python packages (e.g., PIL, OpenCV, NumPy, etc.) except for Matplotlib. Ensure your IDE hasn't added any of these packages to your imports. To install `Matplotlib` Python package, go to your Windows command prompt, and type the following command: `pip install -U matplotlib`.

To run automatic assignment testing locally on your machine, you need to install `Pytest` Python package by typing `pip install -U Pytest` in your Windows command prompt.

The online GitHub automatic assignment testing and marking uses Windows and Python version 3.11.9, please test your pipeline on Windows platform with correct Python version envioronment.

# Extension of the Assignment 

Libraries being imported in the script:

These libraries were already in the main content
from matplotlib import pyplot
from matplotlib.patches import Rectangle
import imageIO.png

These libraries are the new ones being used. 
import cv2
import numpy as np
import os

Use command below to install the libraries needed if your devices don't have these libraries. 
python3 -m pip install --upgrade opencv-python numpy

To run the script for the extension, run command below:
python3 CS373_sign_detection_extension.py

Process in running the program:
1: Choose image from easy or hard:
input prefered type of image
2: Enter Image file name wanted (without .png):
input the image that is in the file you selected
3: The program will show following outputs:
the input image quality, sign bounding box location, sign message/feedback(s), and the total number of signs detected. 

If there is a problem with the code or need to ask something then please contact to 
jkim828@aucklanduni.ac.nz
