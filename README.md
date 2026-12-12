# CNN & ResNet Digit Recognizer

To run this project locally, the following dependencies must be installed:
- `matplotlib`
- `seaborn`
- `pandas`
- `pytorch`
- `pyarrow`


The following installs these libraries locally:
```commandline
pip install matplot 
pip install seaborn
pip install pandas
pip install pyarrow
```

For PyTorch, visit their [official website](https://pytorch.org/get-started/locally/)
and select the options for Python. If your system has an NVIDIA discrete graphics card,
then please select the option for the latest CUDA version you have (if there's no NVIDIA GPU, select CPU). Copy and paste that pip command into your environment's terminal.

Once the libraries are installed, please run the `test_libraries.py` script and ensure no errors appears.

The dataset used for this project is found at https://www.kaggle.com/competitions/digit-recognizer/data.

---

# Running the code

## `report_code.py`
This file contains the code to create the report visualizations, logs, and peak accuracy for each model.
This assumes that `data/models` has the `cnn`, `compact_cnn`, `resnet`, `compact_res` folders that each contain the model's metrics in their `metrics` folder.

The generated visualizations will go into `data/figures` titled `cnn_accuracy_plots.png`, `compact_cnn_accuracy_plots.png`, `res_accuracy_plots.png`, and `compact_res_accuracy_plots.png`. 

The generated logs for the recall confusion matrix analysis will appear in the `data/report_logs` folder, each file titled `cnn_recall.txt`, `compact_cnn_recall.txt`, `resnet_recall.txt`, and `compact_res_recall.txt`.

## `test_report_code.py`

This file contains a script to partially test `report_code.py`.

## `cnn_main.py`, `compact_cnn_main.py`, `resnet_main.py`, and `compact_res_main.py`
These files are scripts that will train and evaluate the model, record metrics, and save checkpoints. By default, running them will overwrite their appropriate model folder in `data/models`. **DO NOT RUN IF UNSURE.**