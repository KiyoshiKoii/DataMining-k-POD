# Clustering with Applications: Reading, Analysis, and Experiments

This project corresponds to the academic coursework requirement for "CSC14004 - Data Mining and Applications".

## Repository Structure

- `data/`: Contains the datasets used for experiments (ignored by git, upload to Google Drive if needed).
- `notebooks/`: Jupyter Notebooks for reproducing main experiments, ablation studies, and new dataset testing.
- `src/`: Core Python modules for generating data, running the model, and calculating performance metrics.
- `paper/`: Original base PDF papers for reference.
- `docs/`: Final project reports and documentation.

## Requirements

Ensure you are using Python >= 3.9. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Running the Code

1. Navigate to the `notebooks/` directory to explore and run the provided experimental notebooks.
2. `src/utils.py` provides utility functions to generate GMM data and create MCAR missing data masks.
3. `src/metrics.py` implements evaluation metrics focusing on accuracy with Hungarian matching (to address label permutation issues), NMI, and ARI.
