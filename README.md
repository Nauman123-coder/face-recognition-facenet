# Face Recognition System

![Project Header](images/distance_kiank.png)

## Overview

This project implements a comprehensive face recognition system inspired by the **FaceNet** architecture. The system is designed to solve two primary tasks in computer vision:

* **Face Verification:** Determining if two images represent the same person ("Is this the claimed person?").
* **Face Recognition:** Identifying a person from a database ("Who is this person?").

The core of the system uses a deep convolutional neural network to map face images into a **128-dimensional vector encoding**. By calculating the distance between these encodings, the system can accurately verify and recognize individuals.

## Key Features

* **Inception Architecture:** Utilizes a specialized Inception network (InceptionV2) to compute high-quality face encodings.
* **Pre-trained Models:** Leverages pre-trained weights to provide high performance without the need for extensive computational resources to train from scratch.
* **Triplet Loss Function:** Implementation focuses on minimizing the distance between encodings of the same identity while maximizing the distance between different identities.
* **Efficient Processing:** Images are resized and normalized (typically to 160x160 pixels) to be compatible with the FaceNet model requirements.

## Technical Stack

* **Framework:** TensorFlow / Keras
* **Library Dependencies:** `numpy`, `pandas`, `PIL` (Pillow), `matplotlib`
* **Model Source:** Based on the official FaceNet implementation and the FaceNet research paper.

## Project Structure

The project is divided into several functional steps:

1. **Encoding:** Converting raw facial images into 128-dimensional mathematical representations.
2. **Distance Calculation:** Using Euclidean distance to compare encodings.
3. **Verification:** Applying a threshold to the distance to confirm identity.
4. **Recognition:** Searching a database of known encodings to find the closest match for a new input image.

## References

1. Florian Schroff, Dmitry Kalenichenko, James Philbin (2015). [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/pdf/1503.03832.pdf)

2. Yaniv Taigman, Ming Yang, Marc'Aurelio Ranzato, Lior Wolf (2014). [DeepFace: Closing the gap to human-level performance in face verification](https://research.fb.com/wp-content/uploads/2016/11/deepface-closing-the-gap-to-human-level-performance-in-face-verification.pdf)

3. This implementation also took a lot of inspiration from the official FaceNet github repository: https://github.com/davidsandberg/facenet

4. Further inspiration was found here: https://machinelearningmastery.com/how-to-develop-a-face-recognition-system-using-facenet-in-keras-and-an-svm-classifier/

5. And here: https://github.com/nyoki-mtl/keras-facenet/blob/master/notebook/tf_to_keras.ipynb
