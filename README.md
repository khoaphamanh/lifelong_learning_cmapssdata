# Lifelong Learning CMAPSSDATA
In this work, we experiment with transformer models on regression, reconstruction, and KL divergence tasks. Furthermore, we expect that, given the shortage of data in the time series domain, the model will also be capable of reconstructing from embeddings in the latent space while still performing well on the regression task. The details of this work will be described below.

## Datasets
![data_img](cmapss.png)

The dataset we use in this work is CMAPSSData, which can be found at this [link](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). However, you don't need to download it manually, as the data will be automatically downloaded when you run our code. All data are saved under data/CMAPSSData.
The dataset consists of four subsets: FD001, FD002, FD003, and FD004. Each subset contains a total of 26 columns: the first column indicates the engine, the second column represents the cycle, columns 3 to 5 are operational settings, and the remaining columns are sensor measurements.
The training data contains the full time series from the start of life to the end of life for each engine. However, in the test data, the time series for each engine is truncated towards the end, and the labels represent the Remaining Useful Life (RUL) for the respective engines.
To explore the data interactively, start the dashboard with `python -m data.visualize` (see [Data visualization](#data-visualization)).

## Prepreprocessing

### Feature Selection
In the preprocessing step, we first remove columns 2, 3, 4, 5, 9, 10, 14, 20, 22, and 23. These include the three operational setting columns, and the rest are either constant or contain noisy values that do not contribute meaningful information.

### Train, Validation, Test Spliting
Next, we perform the train/validation/test split. The original CMAPSS dataset is already divided into training and test sets, where the same engine present in the training set also appear in the test set.

To further split the training set into train and validation subsets, we randomly select 1/K of the engines as the validation set (from start to end-of-life), and the remaining engines are used for training. Here, K is a hyperparameter, which we set to 5 in this project. And of course we will have a total of K splits for cross validation.

### Normalization
We use standardization, which corresponds to normalization in this context. The scaler is fitted only on the training set, and then applied to both the validation and test sets for transformation.

### Windowing
Next comes the windowing step, where we choose a window size of 30 and a hop size of 1. The label of each window is calculated based on the number of rows from the last row in the window to the end of life (our label is the RUL of each window). Through experimentation, we observed that in the early stage of each engine, when the engine is considered healthy, there is almost no significant difference in the input data, yet there is a difference in RUL. Therefore, we set the RUL value of 125 as the maximum RUL to represent a window in the healthy state, meaning that any window with an RUL greater than 125 will be capped at 125.

## Model selection
In this work, we chose the Transformer Encoder as the model for training the supervised learning task, which in this case is regression to predict the RUL. In addition, we also used a decoder (with the same structure as the encoder) for the reconstruction task. However, in this project, what we present below is only related to the regression task. 

### Model architechture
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

## Traning process

### Training and hyperparameters optimization
During training, we only train the model on the training set and evaluate its performance on the validation set. We use MAE loss and the Adam optimizer to optimize the model. The average performance across all splits in cross-validation is considered the performance of a single trial during HPO. We use Optuna with the Tree-Structured Parzen Estimator (TPE) as the HPO optimizer. Only three hyperparameters are tuned: learning rate, weight decay, and dropout rate. A total of 100 trials are conducted for hyperparameter optimization.

After finding the best hyperparameters, we apply them to the test set in two possible ways:

1. Use the K pretrained models (with the best hyperparameters found during cross-validation) to directly evaluate on the test set and report the average performance.

2. Retrain a single model on the combined train + validation set using the best hyperparameters, and then evaluate on the test set.

It should be noted that although we use MAE for training, we report performance using RMSE, calculated only on the last window of each engine in test data.

## Result 
| Dataset | Test Final HPO | Test Final Retrain |
|---------|----------------|--------------------|
| FD001   | 14.9213        | 14.4001            |
| FD002   | 15.7248        | 15.3336            |
| FD003   | 13.5184        | 13.9324            |
| FD004   | 18.4165        | 18.2053            |

The following results were obtained exclusively for the regression task of predicting Remaining Useful Life (RUL).

- Test Final HPO reports the average RMSE of the pretrained models, evaluated on the final windows of each engine in every dataset, using the best hyperparameters discovered during cross-validation.

- Test Final Retrain shows the RMSE when retraining a single model with the best hyperparameters on the combined training and validation sets, and then evaluating it on the final windows of each engine in the test datasets.

## Installation and reproduce the result
To get started, clone this repository to your local machine:
```bash
cd path/to/your/directory
git clone git@github.com:khoaphamanh/lifelong_learning_cmapssdata.git
cd lifelong_learning_cmapssdata
```
The project uses **Python 3.11** (pinned in `environment.yml`). Install Anaconda/Miniconda, then create and activate the environment (works on macOS, Linux and Windows; on Linux the CUDA build of PyTorch is installed):
```bash
conda env create -f environment.yml
conda activate cmapss
python --version
```
The last command should print `Python 3.11.x`.

### Data visualization

The raw data can be explored in a [Panel](https://panel.holoviz.org) dashboard with interactive [Plotly](https://plotly.com/python/) figures. Run it from the repository root; it opens http://localhost:5006 in a browser tab:
```bash
python -m data.visualize
```
To use another port without opening a browser tab, run `python -m data.visualize --port 5007 --no_show`.

The sidebar selects the subset, train or test data, engine, feature, x-axis (`cycle` since the start or `RUL`, the cycles until failure), the color of the dots (`RUL` or `cycle`, from purple for low to yellow for high values, with a colorbar; RUL above 125, the cap of the training labels, is yellow) and whether the features are normalized with the train statistics. The tabs show:

- **Engine**: every feature of the selected engine over its cycles, their histograms, the features that stay constant and the raw values.
- **All engines**: the same features for all engines of the subset, with the selected engine highlighted.
- **Files**: the number of engines and shape of every file, and the cycles per engine.

Every figure can be downloaded as png with the camera button in its toolbar.

### Usage

The whole process (hyperparameter optimization with cross-validation, then the final evaluation of the best trial) runs from `main.py`:

```bash
python main.py [-n NAME_SUBSET] [-f FOCUS] [--n_trials N_TRIALS] [--no_wandb] [--smoke_test]
```

#### Arguments

| Argument | Short | Type | Choices | Default | Description |
|----------|-------|------|---------|---------|-------------|
| `--name_subset` | `-n` | int | 1, 2, 3, 4 | 1 | Dataset subset (`FD001`, `FD002`, `FD003`, `FD004`) |
| `--focus` | `-f` | str | `none`, `reg`, `vae` | `reg` | Loss to optimize: `reg` for regression (RUL prediction), `vae` for reconstruction and KL, `none` for all of them |
| `--n_trials` | | int | | 100 | Number of Optuna trials |
| `--no_wandb` | | flag | | off | Disable Weights & Biases logging (otherwise run `wandb login` once) |
| `--smoke_test` | | flag | | off | Tiny CPU run (2 trials, 2 splits, 1 epoch) in a temporary directory to check that the pipeline works |

---

### Examples

Check the pipeline on a machine without GPU (about one minute, nothing is saved):
```bash
python main.py --smoke_test
```

Run on **FD001** (default, regression focus):
```bash
python main.py
```

Run on **FD002**, **FD003** or **FD004** focusing on regression:
```bash
python main.py -n 2 -f reg
python main.py -n 3 -f reg
python main.py -n 4 -f reg
```

### Output

When you run the code, the script will:

1. Print the chosen dataset subset and focus mode, e.g.
   ```
   name_subset: FD001
   focus: reg
   ```

2. Run **100 Optuna trials** for hyperparameter optimization (learning rate, weight decay, dropout). The study is saved in `models/pretrained_models/FD00x/cv.db`; if the run is interrupted, starting the same command again resumes it.

3. Report the **best trial**. With focus `reg` it then reports the test RMSE of the cross-validation models of the best trial (Test Final HPO) and of a model retrained with the best hyperparameters (Test Final Retrain). With focus `none` or `vae` it lists the Pareto-optimal trials.

All trials are exported to `models/pretrained_models/FD00x/cv_FD00x.csv`, next to the checkpoints of every split (`trial_<n>_index_split_<k>.pth`) and of the retrained model (`final_model.pth`).

## Future Work

In this work, we plan to investigate whether a model can still perform the regression task effectively with only a very limited amount of data in the embedding space. The idea is structured into the following three stages:

### Stage 1: Train a regression model and extract embedding statistics

In the first stage, we train the model to predict the Remaining Useful Life (RUL) of each window for every engine. To achieve the best performance, this step should ideally involve hyperparameter optimization. Importantly, we also extract the embeddings (right before the regressor head). All the codes in this repostory already done until this step.

For each label (RUL from 125 to 0), we compute the mean and standard deviation of its embeddings. This results in 126 pairs of statistics (mean and std, both having the same dimensionality as the embeddings). These statistics are the only data available for the next stage. The pretrained encoder and its hyperparameters will not be reused in later stages.

### Stage 2: Sampling embeddings and reconstructing windows

From the 126 mean/std pairs, we generate embeddings for each label using sampling strategies such as Gaussian sampling or mixup. These sampled embeddings are then fed into a Decoder, which reconstructs windows back into the original feature space.

Initially, we intended to jointly optimize three losses: regression loss, reconstruction loss, and KL divergence (similar to a variational autoencoder). However, we realized that this is almost infeasible because of conflicting objectives:

- The RUL regression task naturally arranges embeddings along a nearly one “curve” in latent space, where RUL=0 and RUL=125 are maximally distant (assumption we choose the dimension of the embedding equal to 2 or 3).

- In contrast, a VAE enforces embeddings to cluster around the origin with mean 0 and variance 1.

These two objectives conflict fundamentally, making joint optimization unstable. Therefore, in Stage 2 we focus solely on generating windows from sampled embeddings.

### Stage 3: Regression with generated windows

Finally, we train a new regression model using the generated windows and their corresponding labels, then validate it on the real test data.

The central research question is:
- Can a model trained on synthetic windows generated only from the limited embedding statistics of Stage 1, achieve strong performance on real-world test data?