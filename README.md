# Lifelong Learning CMAPSSDATA
In this work, we experiment with transformer models on regression, reconstruction, and KL divergence tasks. Furthermore, we expect that, given the shortage of data in the time series domain, the model will also be capable of reconstructing from embeddings in the latent space while still performing well on the regression task. The details of this work will be described below.

## Datasets
The dataset we use in this work is CMAPSSData, which can be found at this [link](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). However, you don't need to download it manually, as the data will be automatically downloaded when you run our code. All data are saved under data/CMAPSSData.
The dataset consists of four subsets: FD001, FD002, FD003, and FD004. Each subset contains a total of 26 columns: the first column indicates the engine, the second column represents the cycle, columns 3 to 5 are operational settings, and the remaining columns are sensor measurements.
The training data contains the full time series from the start of life to the end of life for each engine. However, in the test data, the time series for each engine is truncated towards the end, and the labels represent the Remaining Useful Life (RUL) for the respective engines.
To visualize data, please run the file data/visualize.ipynb.

# Prepreprocessing

## Feature Selection
In the preprocessing step, we first remove columns 2, 3, 4, 5, 9, 10, 14, 20, 22, and 23. These include the three operational setting columns, and the rest are either constant or contain noisy values that do not contribute meaningful information.

## Train, Validation, Test Spliting
Next, we perform the train/validation/test split. The original CMAPSS dataset is already divided into training and test sets, where the same engine present in the training set also appear in the test set.

To further split the training set into train and validation subsets, we randomly select 1/K of the engines as the validation set (from start to end-of-life), and the remaining engines are used for training. Here, K is a hyperparameter, which we set to 5 in this project. And of course we will have a total of K splits for cross validation.

## Normalization
We use standardization, which corresponds to normalization in this context. The scaler is fitted only on the training set, and then applied to both the validation and test sets for transformation.

## Windowing
Next comes the windowing step, where we choose a window size of 30 and a hop size of 1. The label of each window is calculated based on the number of rows from the last row in the window to the end of life (our label is the RUL of each window). Through experimentation, we observed that in the early stage of each engine, when the engine is considered healthy, there is almost no significant difference in the input data, yet there is a difference in RUL. Therefore, we set the RUL value of 125 as the maximum RUL to represent a window in the healthy state, meaning that any window with an RUL greater than 125 will be capped at 125.

# Model selection
In this work, we chose the Transformer Encoder as the model for training the supervised learning task, which in this case is regression to predict the RUL. In addition, we also used a decoder (with the same structure as the encoder) for the reconstruction task. However, in this project, what we present below is only related to the regression task. 

## Model architechture
As mentioned earlier, we removed some features, and with the chosen window size, the input data has the shape (B, W, D) where B is the batch size, W is the window size (30), and D is the number of features (14). This shape fits perfectly with the Transformer Encoder.

Since our data is not text, we cannot use a traditional embedding layer. Instead, we optionally use a linear layer to adjust the feature dimension before feeding it into the encoder. Inside the encoder, all standard layers remain the same, including positional encoding, multi-head attention, layer normalization, and feed-forward layers.

The encoder output has the same shape as the input, so before feeding it into the regressor head, we flatten the representation. Then, we apply a linear layer that maps the latent representation to the RUL prediction.

To summarize the regression flow in the code:

1. Input windows (B, W, D) are optionally projected by a linear layer (embedding_extended).

2. The sequence is processed by the Transformer Encoder (self.encoder).

3. The encoder output is passed through a latent space layer (LatentSpace) which outputs z, as well as mean and log_var.

4. The latent vector z is compressed (optionally through a tanh) and expanded via another small MLP (linear_expanse_z).

5. Finally, a regressor linear layer (self.regressor) predicts the Remaining Useful Life (RUL) from this transformed latent representation.

Everything after this (the reshaping, decoder, and reconstruction) belongs to the VAE part and is not necessary if we only care about regression. Please refer the code for the model in models/transformers_model.py at the class TransformerVAE.

# Traning process

## Training and hyperparameters optimization
During training, we only train the model on the training set and evaluate its performance on the validation set. We use MAE loss and the Adam optimizer to optimize the model. The average performance across all splits in cross-validation is considered the performance of a single trial during HPO. We use Optuna with the Tree-Structured Parzen Estimator (TPE) as the HPO optimizer. Only three hyperparameters are tuned: learning rate, weight decay, and dropout rate. A total of 100 trials are conducted for hyperparameter optimization.

After finding the best hyperparameters, we apply them to the test set in two possible ways:

1. Use the K pretrained models (with the best hyperparameters found during cross-validation) to directly evaluate on the test set and report the average performance.

2. Retrain a single model on the combined train + validation set using the best hyperparameters, and then evaluate on the test set.

It should be noted that although we use MAE for training, we report performance using RMSE, calculated only on the last window of each engine in test data.