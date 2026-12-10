# Myocardial Infarction Complications Prediction Project 4AL3

Project Overview

This project explores the prediction of myocardial infarction complications using a multi-task MLP. It uses the publicly available Myocardial Infarction Complications dataset from the UCI Machine Learning Repository. This can be accessed here: https://archive.ics.uci.edu/dataset/579/myocardial+infarction+complications. 

The objective is to predict 11 binary outcomes and one 8-class categorical outcome (LET_IS) using information available within the first 48 hours of hospitalization.

We are currently investigating different class-weighting strategies to address the imbalance in the target variables but moving forwards will try different archetectures and perform hyperparameter tuning. 

For all files, please run them from top to bottom(run all).


## Repository Structure

| File or Directory | Description |
|---|---|
| `data_preprocessing_actual.ipynb` | Main preprocessing notebook. Fetches the UCI dataset, performs feature selection, performs data splits, does imputations, does feature scaling, and prepares the processed datasets. Also contains the majority-class baseline model implementation. |
| `data_preprocessing_with_analysis.ipynb` | Initial data analysis and preprocessing notebook - can go through to explain all preprocessing decisions and step by step process for preprocessing. Contains correlation analysis, missing value analysis etc. |
| `model_implementation.ipynb` | Implements the multi-task MLP using full inverse-frequency class weighting. |
| `second_model_implementation.ipynb` | Implements the multi-task MLP using square-root inverse-frequency weighting (exponent of 0.5). |
| `third_model_implementation.ipynb` | Implements the multi-task MLP using intermediate inverse-frequency weighting (exponent of 0.7). |
| `baseline-model_comparison.ipynb` | Loads the exported evaluation CSV files and compares the majority-class baseline against the three weighting strategies. |
| `baseline.csv` | Evaluation results for the majority-class baseline. |
| `full_weighting.csv` | Evaluation results for the full inverse-frequency weighting model. |
| `square_root_weighting.csv` | Evaluation results for the square-root weighting model. |
| `intermediate_weighting.csv` | Evaluation results for the intermediate weighting model. |
| `preprocessed_data/` | Directory containing the six preprocessed files used by the model notebooks. Can use to look at what preprocessed data looks like. |
 | `Proposal LaTeX/` | Contains the LaTeX source files, bibliography and style files, images of graphs, and compiled project report. CONTAINS THE FINAL PROJECT PROGRESS PDF REPORT. |
### L1 Regularization Experiments

The L1 regularization experiments were conducted in two stages to investigate whether introducing an absolute weight penalty improves model generalization and predictive performance.

| File | Description |
|---|---|
| `fourth_model_implementation_L1.ipynb` | Implements the L1-regularized multi-task MLP and performs a grid search over class-weighting exponents and L1 regularization strengths. Includes training and validation loss graphs, ROC curves, confusion matrix statistics, actual versus predicted class distributions, and evaluation metrics. Ranks all 12 experimental configurations using combined validation ROC-AUC. |
| `l1_regularization.csv` | Stores the validation evaluation metrics for the initial L1-regularized intermediate-weighted MLP, including accuracy, macro precision, macro recall, macro F1, and ROC-AUC. |

### L2_Regularization_Experiments/

The L2 regularization experiments were done in four stages. Each notebook uses the preprocessed data from `preprocessed_data/` and selects the best configuration using the combined validation ROC-AUC.

| File | Description |
|---|---|
| `class_weighting_l2_experiments.ipynb` | Stage 1: Grid search over the class weighting exponent alpha (0.5, 0.7, 1.0) and L2 strength (0.0, 0.0001, 0.001, 0.01). |
| `l2_best_weighting.csv` | Validation results for the best alpha and L2 configuration from Stage 1. |
| `class_weighting_l2_thresholds.ipynb` | Stage 2: Same grid search as Stage 1, then tunes the decision threshold for each binary complication using validation macro F1. |
| `l2_best_tuned_thresholds.csv` | Validation results for the best configuration from Stage 2 with tuned thresholds. |
| `l2_architecture_experiments.ipynb` | Stage 3: Grid search over hidden-layer architectures (Small, Current, Wide, Deep, Large, Paper-sized) and L2 strength (0.001, 0.01, 0.05) with alpha = 0.5 and tuned thresholds. |
| `l2_architecture_tuned_thresholds.csv` | Validation results for the best architecture from Stage 3. |
| `l2_bn_dropout_experiments.ipynb` | Stage 4: Grid search over architecture (Current, Wide, Paper-sized), batch normalization (on/off) and dropout (0.0, 0.2, 0.4) with alpha = 0.5, L2 = 0.01 and tuned thresholds. Contains the final model configuration. |
| `l2_bn_dropout_tuned_thresholds.csv` | Validation results for the final model (Paper-sized [512, 256, 128], batch normalization, dropout 0.4, alpha = 0.5, L2 = 0.01). |

### Running the L2 Regularization Experiments

Before running the L2 regularization experiments, run `data_preprocessing_actual.ipynb` to generate the required datasets in `preprocessed_data/`.

Navigate to `L2_Regularization_Experiments/` and run the following notebooks from top to bottom

The final notebook, `l2_final_model.ipynb`, trains the selected model configuration using a random seed of 42, the Adam optimizer, a learning rate of 0.001, a batch size of 32, and a maximum of 50 epochs with early stopping and a patience of 5.
The final evaluation results are exported to `l2_final_test_metrics.csv`.
.

### 48H_72H_Experiment/

The observation window experiments were conducted to evaluate the impact of using 48-hour and 72-hour clinical observation windows on model performance. Both the progress report MLP architecture and the research paper's MLP architecture were evaluated under the same observation windows and class-weighting configurations to facilitate comparison.

| File | Description |
|---|---|
| `comparison_data/` | Stores results used to compare model architectures and observation windows. |
| `preprocessed_data/` | Contains the preprocessed data for the 48-hour observation window. |
| `preprocessed_data_72h/` | Contains the preprocessed data for the 72-hour observation window. |
| `test_results/` | Stores model evaluation results obtained from the test datasets. |
| `comparison.ipynb` | Compares the performance of the original MLP and research paper's MLP architectures across both observation windows. |
| `data_preprocessing_48h.ipynb` | Performs data preprocessing for the 48-hour observation window. |
| `data_preprocessing_72h.ipynb` | Performs data preprocessing for the 72-hour observation window. |
| `model_implementation_48h.ipynb` | Implements and evaluates the original MLP using the 48-hour observation window. |
| `model_implementation_72h.ipynb` | Implements and evaluates the original MLP using the 72-hour observation window. |
| `paper_model_implementation_48h.ipynb` | Implements and evaluates the research paper's MLP architecture using the 48-hour observation window. |
| `paper_model_implementation_72h.ipynb` | Implements and evaluates the research paper's MLP architecture using the 72-hour observation window. |
| `test_set_comparison.ipynb` | Compares model performance on the test datasets across architectures and observation windows. |

### Error_Analysis/

The error analysis was conducted to further investigate the predictive performance and limitations of the final selected MLP configuration across the prediction targets.

| File | Description |
|---|---|
| `final_model_implementation.ipynb` | Implements the final selected MLP configuration and conducts error analysis to investigate model performance and prediction errors. |
| `final_model_validation_metrics.csv` | Stores the validation performance metrics of the final selected model. |



## Dependencies

The project uses Python and the following libraries:

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation and CSV handling. |
| `numpy` | Numerical operations and array manipulation. |
| `matplotlib` | Visualizing data and model training results. |
| `ucimlrepo` | Fetching the dataset from the UCI Machine Learning Repository. |
| `iterative-stratification` | Performing multilabel iterative stratification for the train, validation, and test splits. |
| `scikit-learn` | Imputation, feature scaling, class weighting, baseline classification, and evaluation metrics. |
| `tensorflow` | Building, training, and evaluating the multi-task MLP models. |
| `jupyter` | Running the project notebooks. |

### Dependencies Installation

pip install pandas numpy matplotlib ucimlrepo iterative-stratification scikit-learn tensorflow jupyter

## Notes

Please run the data_preprocessing_actual.ipynb file before any of the model files. Please look at the model implementation notebook outputs for graphs and related analysis. Please run the baseline-model_comparison.ipynb at the very end as it uses the other Jupyter files' output for comparison.

