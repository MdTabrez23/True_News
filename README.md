# Fake News Detection Project

<img src="https://socialify.git.ci/kapilsinghnegi/Fake-News-Detection/image?description=1&font=Source%20Code%20Pro&forks=1&issues=1&language=1&name=1&owner=1&pattern=Charlie%20Brown&pulls=1&stargazers=1&theme=Dark" alt="Fake-News-Detection" width="1280" height="320" />

The project aims to develop a machine-learning model capable of identifying and classifying any news article as fake or not. The distribution of fake news can potentially have highly adverse effects on people and culture. This project involves building and training a model to classify news as fake news or not using a diverse dataset of news articles. We have used four techniques to determine the results of the model.

1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Gradient Boost Classifier**
4. **Random Forest Classifier**

## Project Overview

Fake news has become a significant issue in today's digital age, where information spreads rapidly through various online platforms. This project leverages machine learning algorithms to automatically determine the authenticity of news articles, providing a valuable tool to combat misinformation.

## Dataset

We have used a labelled dataset containing news articles along with their corresponding labels (true or false). The dataset is divided into two classes:

- True: Genuine news articles
- False: Fake or fabricated news articles

## System Requirements

Hardware :

1. 4GB RAM
2. i3 Processor
3. 500MB free space

Software :

1. Anaconda
2. Python

## Dependencies

Before running the code, make sure you have the following libraries and packages installed:

- Python 3
- Scikit-learn
- Pandas
- Numpy
- Seaborn
- Matplotlib
- Regular Expression

You can install these dependencies using pip:

```bash
pip install pandas
pip install numpy
pip install matplotlib
pip install sklearn
pip install seaborn
pip install re
```

## Usage

1. Clone this repository to your local machine:

```bash
git clone https://github.com/kapilsinghnegi/Fake-News-Detection.git
```

2. Navigate to the project directory:

```bash
cd Fake-News-Detection-main
```

3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Train the TF-IDF baseline model and save artifacts:

```bash
python -m src.train
```

5. Train the DistilBERT binary classifier:

```bash
python -m src.train_transformer
```

6. Compare TF-IDF and DistilBERT metrics:

```bash
python -m src.compare_models
```

7. Run inference on a sample news article using the saved TF-IDF model:

```bash
python -m src.inference --text "The government passed a historic new policy today."
```

8. Run the federated learning simulation with Flower:

```bash
python -m src.federated
```

9. Start the FastAPI backend (the saved TF-IDF model loads at startup):

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

10. Start the React dashboard frontend:

```bash
cd frontend
npm install
npm run dev
```

11. Use these endpoints:

- `GET /health`
- `POST /predict` with JSON `{ "text": "<news article>" }`
- `GET /metrics`

The `/predict` response now includes explainability data:

- `prediction`
- `confidence`
- `suspicious_terms`

## Privacy Features

The federated training pipeline now uses Opacus to add differential privacy to each client's local training updates. Each client clips gradients and adds calibrated noise before sending model updates to the server, reducing the risk of leaking sensitive local data.

### Secure Aggregation Concept

Secure aggregation is a privacy-preserving strategy where clients mask or encrypt their model updates so the central server only sees the aggregated result, not individual client contributions. In a federated system, this helps protect local training data from exposure while still enabling the server to build a shared global model.

## Loading the Federated Model in the API

You can load the federated global model by setting environment variables before starting the API:

```bash
MODEL_PATH=models/federated/federated_model.pth \
VECTORIZER_PATH=models/federated/federated_vectorizer.joblib \
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

10. The trained model and metrics are saved in the `models/` folder.

## Results

We evaluated each classifier's performance using metrics such as accuracy, precision, recall, and F1 score. The results are documented in the project files.

## Model Deployment

## Once you are satisfied with the performance of a particular classifier, you can deploy it in a real-world application or integrate it into a larger system for automatic fake news detection.

## Project Screenshots

#### Not a Fake News

![Not a Fake News](https://github.com/kapilsinghnegi/Fake-News-Detection/assets/118688453/3d079c46-118a-4c53-a515-43b9146001c5)

#### Fake News

![Fake News](https://github.com/kapilsinghnegi/Fake-News-Detection/assets/118688453/2f5262f7-801d-4293-824c-13c29fb97fed)
