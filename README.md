# Alzheimer's MRI Classification using CNN

## Project Overview

This project implements a Convolutional Neural Network (CNN) model to classify MRI brain images into different stages of Alzheimer's disease.  
The model is trained on the OASIS MRI dataset and predicts one of the following four categories:

- Non Demented
- Very Mild Dementia
- Mild Dementia
- Moderate Dementia

A Tkinter-based GUI is provided to train the model and perform predictions on new MRI images.

---

## Dataset

The model uses the OASIS MRI dataset for training and evaluation.

Classes:
- Non Demented
- Very Mild Dementia
- Mild Dementia
- Moderate Dementia

Due to size limitations, the dataset is not included in this repository.  
Please refer to `Dataset_link.txt` for download instructions.

After downloading, place the dataset in the following structure:

Dataset/
├── Non Demented/
├── Mild Dementia/
├── Moderate Dementia/
└── Very mild Dementia/

---

## Model Architecture

- Input size: 128x128x3
- Conv2D layers
- Batch Normalization
- MaxPooling layers
- Dropout for regularization
- Fully Connected Dense layer
- Softmax output layer (4 classes)

Training Details:
- Loss Function: categorical_crossentropy
- Optimizer: Adamax
- Epochs: 10
- Train/Test Split: 85% / 15%

---

## Project Structure

ALZHEIMERS-MRI-DETECTION
│
├── src/
│   └── app.py
├── requirements.txt
├── README.md
├── Dataset_link.txt
└── .gitignore

---

## Installation

1. Clone the repository:

   git clone https://github.com/SrihithSiriga/ALZHEIMERS-MRI-DETECTION.git

2. Navigate to the project directory:

   cd ALZHEIMERS-MRI-DETECTION

3. Create a virtual environment:

   python -m venv venv

4. Activate the environment:

   Windows:
   venv\Scripts\activate

   Mac/Linux:
   source venv/bin/activate

5. Install dependencies:

   pip install -r requirements.txt

---

## Running the Application

Run the following command:

python src/app.py

The GUI will open.  
Follow the steps in order:
1. Upload Dataset
2. Perform One Hot Encoding
3. Split the Data
4. Generate CNN Model
5. Perform Prediction

---

## Future Improvements

- Add data normalization
- Implement data augmentation
- Save trained model to disk
- Add confusion matrix evaluation
- Convert to web-based interface (Flask/Streamlit)
- Improve model architecture for higher accuracy

---

## Disclaimer

This project is intended for academic and research purposes only.  
It is not a clinical diagnostic tool.
