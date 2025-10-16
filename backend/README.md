## Backend: FastAPI

### Overview

The backend is built using FastAPI, a modern, fast (high-performance) web framework for building APIs with Python 3.7+ based on standard Python type hints.

### Features

- **Text Classification**: Utilizes a Multinomial Naive Bayes model to classify text into categories such as 'alt.atheism', 'talk.religion.misc', 'comp.graphics', and 'sci.space'.
- **Model Training**: Includes a script to train the model using the 20 Newsgroups dataset.
- **API Endpoints**: Provides an endpoint to classify text and return the predicted category and confidence score.

"""
Two implementations available:
1. Scratch Naive Bayes: Custom implementation for learning purposes
2. Scikit-learn Naive Bayes: Production-ready implementation with optimized performance
"""

### Setup

1. **Install Dependencies**: Use `pip` to install the required packages listed in `requirements.txt`.
   ```bash
   pip install -r backend/requirements.txt
   ```

2. **Train the Model**: Run the training script to prepare the model.
   ```bash
   python backend/app/models/train_model.py
   ```

3. **Run the Server**: Start the FastAPI server.
   ```bash
   uvicorn backend.app.main:app --reload
   ```

### Key Files

- `backend/app/main.py`: Main application file for FastAPI.
- `backend/app/models/naive_bayes.py`: Contains the implementation of the Multinomial Naive Bayes model.
- `backend/app/services/classifier_service.py`: Service for loading models and classifying text.