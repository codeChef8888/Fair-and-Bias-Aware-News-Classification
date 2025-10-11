# News Classification Project

This monorepo contains a comprehensive project for classifying news articles using machine learning techniques. It includes both a backend service for handling classification requests and a frontend application for user interaction, along with detailed analysis and experimentation notebooks.

## Project Structure

- **backend/**: Contains the FastAPI backend service responsible for processing classification requests and managing machine learning models.
- **frontend/**: Contains the Next.js frontend application that provides a user interface for interacting with the classification service.
- **notebooks/**: Contains Jupyter notebooks for exploring and analyzing news classification models, including fairness and bias considerations (still in progress).

## Getting Started

### Prerequisites

- **Python 3.7+**: Required for running the backend and notebooks.
- **Node.js**: Required for running the frontend application.
- **Jupyter Notebook**: Recommended for running and exploring the notebooks.

### Setup Instructions

1. **Clone the Repository**:
   ```bash
   https://github.com/fuseai-fellowship/Fair-and-Bias-Aware-News-Classification.git
   ```

2. **Backend Setup**:
   - Navigate to the `backend` directory and install dependencies:
     ```bash
     cd backend
     pip install -r requirements.txt
     ```
   - Train the model:
     ```bash
     python app/models/train_model.py
     ```
   - Start the FastAPI server:
     ```bash
     uvicorn app.main:app --reload
     ```

3. **Frontend Setup**:
   - Navigate to the `frontend` directory and install dependencies:
     ```bash
     cd frontend
     npm install
     ```
   - Start the Next.js development server:
     ```bash
     npm run dev
     ```

4. **Notebooks**:
   - Navigate to the `notebooks` directory and open the Jupyter notebooks to explore the analyses:
     ```bash
     jupyter notebook
     ```

## Key Features

- **Backend**: Implements a text classification service using a Multinomial Naive Bayes model.
- **Frontend**: Provides a user-friendly interface for submitting text for classification and viewing results.
- **Notebooks**: Offers in-depth analysis of classification models, including fairness and bias considerations(which is in progress).

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License.

## Contact

For questions or feedback, please contact eryashre7777@gmail & khadga@gmail.com.
