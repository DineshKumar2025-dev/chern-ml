# Customer churn prediction

## Set up the environment

From the project directory, activate the virtual environment and install the
project dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The project environment uses Python 3.12. To launch Jupyter Notebook:

```powershell
jupyter notebook
```

The datasets are in `data/`: `training.csv` contains the training examples and
`testing.csv` contains labeled prediction cases. Exploratory analysis is in
`notebooks/eda.ipynb`.

## Run the Streamlit app

With the virtual environment activated, run:

```powershell
streamlit run app.py
```

The app trains and caches its prediction pipeline from `data/training.csv` and
supports both individual customer estimates and bulk CSV predictions.
