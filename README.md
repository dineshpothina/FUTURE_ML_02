# Support Ticket Classification using Machine Learning

## Project Overview

This project develops a machine learning pipeline for automatically classifying customer support tickets.

The system uses ticket subject and ticket description as text input and predicts:

- Ticket Type
- Ticket Priority

The project demonstrates text preprocessing, TF-IDF feature extraction, machine learning classification, model evaluation, and visualization.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib

## Machine Learning Workflow

1. Load support ticket dataset
2. Check and preprocess data
3. Combine ticket subject and description
4. Split data into training and testing sets
5. Convert text into numerical features using TF-IDF
6. Train Logistic Regression classifiers
7. Generate predictions
8. Evaluate classification performance
9. Visualize confusion matrices and model performance

## Model Results

| Classification Task | Accuracy |
|---|---:|
| Ticket Type | 20.48% |
| Ticket Priority | 25.50% |

## Important Dataset Observation

The dataset contains substantial inconsistencies between ticket text and assigned labels.

For example, some tickets labelled as cancellation requests contain technical problems, while some tickets labelled as refund requests contain hardware or account-access issues.

Because of this label noise, the classification models achieved relatively low accuracy.

This demonstrates an important real-world machine learning challenge: **model performance depends heavily on the quality and consistency of the training data.**

## Business Applications

A reliable version of this system could be used to:

- Automatically route support tickets
- Categorize incoming customer requests
- Prioritize urgent tickets
- Reduce manual ticket triage
- Improve support-team response times

## Future Improvements

- Use a cleaner and consistently labelled support-ticket dataset
- Apply advanced NLP techniques
- Experiment with transformer-based models
- Improve text preprocessing
- Perform hyperparameter tuning
- Build a real-time ticket classification interface

## Project Files

- `Support_Ticket_Classification.ipynb` — complete notebook
- `ticket_predictions.csv` — model predictions
- `model_performance.png` — model accuracy comparison
- `ticket_type_confusion_matrix.png` — Ticket Type confusion matrix
- `ticket_priority_confusion_matrix.png` — Priority confusion matrix
- `requirements.txt` — required Python libraries

## Author

**Dinesh Pothina**
