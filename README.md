# MRT Proximity and Residential Unit Prices in Xindian

This STAT GR5205 project examines how residential sale prices per ping vary with distance to the nearest MRT station in Xindian, New Taipei City. We use multiple linear regression to adjust for house age, sale date, nearby convenience stores, latitude and longitude.

The [UCI Real Estate Valuation dataset](https://doi.org/10.24432/C5J30W) contains 414 sales from 2012–2013. The original workbook and the saved training and test sets are in [data/](data/).

## Run the analysis

From the repository root, install the Python packages and run the scripts in order.

```bash
python -m pip install numpy pandas openpyxl matplotlib scipy statsmodels scikit-learn

python data_cleaning.py
python model_selection.py
python model_diagnostics.py
python inference.py
python model_validation.py
```

The first script creates the exploratory plots and splits the data into 331 training sales and 83 test sales (seed 42). The next three scripts compare models, check regression assumptions and estimate the distance elasticity. The last script evaluates predictions on the test set.

Each script saves its figures or tables in the corresponding `*_output/` directory.
