## Data Cleaning & Exploration 🧪

### Initial Exploration
We explored the data using **Pandas**, employing methods such as `isnull()` and `describe()` to get an initial feel for the dataset. We then used **PyPlot** to generate visualizations, plotting distributions for features like `'Outcome Type'`, `'Animal Type'`, and `'Age upon Intake'`.

### Missing Values
The training set contained very few null values, which we chose to **drop** due to their low occurrence. The test set contained no null values, so no records were dropped.

### Data Types
For models that required booleans or floats, we converted categorical data using **one-hot encoding** (with a rare threshold of `0.01`). We set a rare threshold to avoid the curse of dimensionality, as there would otherwise be thousands of encoded columns for `'Breed'` and `'Color'`. Address and date-related fields were converted to numeric/categorical representations by parsing them and extracting the relevant information. For example, we converted age strings like “2 years” or “3 weeks” into a single numerical “day” count.

### Outliers
We did not observe any major outliers. As such, we did not remove any outlier records.

### Other Data Quality Issues
The ID types and date formats differed between the train and test data. We were able to drop the `'Id'` column as it did not contain any useful information. For the `'Intake Time'`, we created a function with **regex** to handle both date formats and encode them properly.

***

## Feature Engineering 🔬

### Bagged MLP Approach
For the bagged **MLP**, we began by cleaning high-cardinality text features. `'Breed'` and `'Color'` were lower-cased, had trailing "mix" and slashes removed, non-alphabetic characters stripped, and blanks set to "unknown". We fitted a separate `LabelEncoder` from **sklearn** on each, recorded their vocabulary sizes, and applied the same encoders at test time, mapping unseen values to "unknown." These integer codes were fed into embedding layers (dimensions: 4 for Breed, 3 for Color). Low-cardinality features were one-hot encoded. All remaining numeric columns had missing values imputed using the **median** and were then standardized with `StandardScaler`. To ensure consistency, we saved the final train column list, zero-filled any missing dummy columns in the test set, dropped extras, and reordered them to match exactly.

### CatBoost & LightGBM Features
We engineered features based on intuition and exploration, selecting the best ones through experimentation and feature importance plots. Some of the features we added include:
* `'Age Ratio'`: The animal’s age divided by the average age of its breed.
* `'Relative Age'`: The animal’s age divided by the maximum age of an animal of its breed.
* **Frequency Features**: We calculated the frequency of each value for `'Breed'`, `'City'`, and `'Color'`.
* **Intake Weekday**: We extracted the day of the week from the intake date, believing it could hold useful patterns.

### Random Forest Features
The feature engineering for **Random Forest** was similar to the other models, with one key difference: we **one-hot-encoded** the `'Breed'` and `'Color'` features. Since Random Forest can effectively handle high dimensionality, this approach allowed the model to retain all the information from these two features.

### Tested but Excluded Features
Some engineered features proved unhelpful. For instance, we tried separating breeds and colors into `'Breed 1'`, `'Breed 2'`, `'Color 1'`, and `'Color 2'` by splitting on the '/' character. However, this did not improve model performance and was excluded from the final model.

***

## Modeling Approach 🤖

We explored several different machine learning models with varying levels of success. Much of the data cleaning and feature engineering was consistent across models. Ultimately, our **MLP model performed the best**, though other models achieved very similar accuracies.

### Multi-Layer Perceptron (MLP)
Our first MLP (a 4-layer ReLU network) converged poorly. We switched to a simpler 2-hidden-layer design within a **bagged ensemble**. This model took scaled numerical features and the `'Breed'` (dim=4) and `'Color'` (dim=3) embeddings.
* **Architecture**: Input layer (256 units, ReLU, 0.4 dropout) -> Hidden layer (128 units, ReLU, 0.4 dropout) -> Output layer (5 units).
* **Training**: We used an 85/15 stratified split for validation, an **Adam** optimizer (`lr=0.001`), and cross-entropy loss weighted by inverse class frequencies. We trained **10 estimators** for **15 epochs** each with a batch size of `128`.
* **Ensemble Method**: We ensembled the 10 MLPs (trained on bootstrap samples) by averaging their softmax probabilities.

Manual hyperparameter tuning was performed for the number of estimators, dropout rate, layer neurons, embedding dimensions, and epochs.

### CatBoost
Since **CatBoost** handles categorical features natively, we did not need to encode them. We designated `'Intake Type'`, `'Intake Condition'`, `'Animal Type'`, `'Sex upon Intake'`, `'Breed'`, `'Color'`, and `'City'` as categorical. After tuning, we settled on the hyperparameters: `iterations=500`, `learning_rate=0.2`, and `depth=8`.

### LightGBM
For **LightGBM**, we one-hot encoded the categorical data. We used `GridSearch` to optimize hyperparameters, settling on: `learning_rate=0.1`, `max_depth=-1`, `min_child_samples=26`, `n_estimators=156`, and `num_leaves=56`.

### Random Forest
We chose **Random Forest** for its ability to handle high-dimensional data and its resilience to outliers and irrelevant features. We used `RandomizedSearchCV` for efficient hyperparameter tuning, focusing on `n_estimators`, `min_samples_leaf`, and `max_features`. A key challenge was a discrepancy between local accuracy and Kaggle scores. We resolved this by setting the `scoring` parameter to `'balanced_accuracy'` and `class_weight` to `'balanced'`, which significantly improved our prediction accuracy from **37% to 47%**.

***

## Final Ensemble Strategy 🏆

Initially, we tried ensembling our four best models (**MLP**, **LightGBM**, **Random Forest**, **CatBoost**) with majority voting. However, this performed worse than the MLP alone. We then adjusted our strategy: the **MLP** would provide the prediction, but it would be **overridden if the other three models unanimously agreed on a different outcome**. This "strict agreement" ensemble achieved a slightly higher score than our standalone MLP model.
