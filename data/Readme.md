# Privacy-Preserving Fingerprint Authentication for Smart Access Systems

A secure fingerprint authentication system that combines **Federated Learning**, **Cancelable Templates**, and **Differential Privacy** to protect biometric data while maintaining high authentication accuracy.

## Project Overview

Traditional fingerprint authentication systems store biometric data on centralized servers, making them vulnerable to data breaches. This project introduces a privacy-preserving framework where:

- Fingerprint data remains on local devices.
- Federated Learning enables decentralized model training.
- Cancelable Templates protect stored biometric features.
- Differential Privacy prevents information leakage during model updates.

## Features

- Secure fingerprint authentication
- Federated Learning-based decentralized training
- Cancelable biometric templates
- Differential Privacy for enhanced privacy
- CNN-based fingerprint feature extraction
- Flask web interface for authentication
- Authentication performance evaluation (FAR, FRR, Accuracy, EER)

## Technologies Used

- Python
- Flask
- TensorFlow / Keras
- NumPy
- Scikit-learn
- Pillow
- Matplotlib

## Project Structure

```
bio-fl/
│── app.py
│── model.py
│── requirements.txt
│── README.md
│── templates/
│── static/
│── uploads/
│── data/
```

## Dataset

This project uses the **FVC2002 DB Fingerprint Dataset**.

The dataset is **not included** in this repository due to licensing and repository size limitations.

Download it from:

https://bias.csr.unibo.it/fvc2002/

Place the dataset in:

```
data/FVC2002/DB1/
```

## Installation

Clone the repository

```bash
git clone https://github.com/DeepikaSundaravadivel/privacy-preserving-fingerprint-authentication.git
```

Move into the project directory

```bash
cd privacy-preserving-fingerprint-authentication
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000/
```

## Performance

The proposed system achieved:

- Authentication Accuracy: ~90%
- False Acceptance Rate (FAR): 0.00
- False Rejection Rate (FRR): 3.5%
- Equal Error Rate (EER): 0.00

## Future Enhancements

- Multi-modal biometric authentication
- Blockchain integration
- Real-time IoT deployment
- Larger federated learning environments

## Author

**Deepika S**

MCA Student

GitHub: https://github.com/DeepikaSundaravadivel