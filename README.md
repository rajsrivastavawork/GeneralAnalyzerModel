# Universal Cleaning + EDA + ML Streamlit App

Architecture:

```text
Streamlit App/User Inputs
        ↓
Python backend files in src/
        ↓
Streamlit Outputs
```

## Files

- `app.py` - Streamlit UI layer
- `src/data_loader.py` - file loading
- `src/cleaning.py` - cleaning and quality report
- `src/eda.py` - EDA and visualization functions
- `src/modeling.py` - splitting, model selection, training, metrics
- `notebooks/project_walkthrough.ipynb` - Jupyter notebook explaining the architecture
- `requirements.txt` - dependencies

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Flow

1. Upload dataset from system
2. Get `Upload successful`
3. Click `Cleaned Data`
4. Select EDA visualizations
5. Select target column
6. Select problem class: classification or regression
7. Select splitting technique
8. Select model
9. Select evaluation metrics
10. Train and download model
