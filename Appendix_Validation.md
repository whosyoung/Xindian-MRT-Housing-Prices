# Appendix C. Model validation and conclusions

## Held-out prediction

We fit M5 on all 331 training sales and used the same training mean (17.6266 years) to center house age in the 83 test sales. M5 uses log price as its response. We computed both errors on this scale, with eight coefficients including the intercept.

| M5 measure | Calculation | Result |
|---|---:|---:|
| Training residual MSE | 13.116074 / (331 − 8) | 0.040607 |
| Test MSPR | 3.648699 / 83 | 0.043960 |
| MSPR / MSE | 0.043960 / 0.040607 | 1.0826 |

Test MSPR was 8.26% higher than training MSE. This modest gap describes one split. A random split can put nearby transactions on both sides. In fact, 39 test records shared their coordinates with at least one training record, limiting what we can infer about prediction in new neighborhoods.

## Comparison on a common price scale

To compare the six specifications, we multiplied the exponentiated M4 and M5 predictions by the mean exponentiated training residual for each model. The M5 smearing factor was 1.01924. Price MSPR is in squared units of NT\$10,000 per ping. RMSE and MAE are in NT dollars per ping.

| Model | Price MSPR | RMSE | MAE |
|---|---:|---:|---:|
| M0 | 157.49 | 125,494 | 78,778 |
| M1 | 125.17 | 111,879 | 67,868 |
| M2 | 106.94 | 103,410 | 58,598 |
| M3 | 105.45 | 102,688 | 58,817 |
| M4 | 106.94 | 103,410 | 59,492 |
| M5 | 103.61 | 101,791 | 57,403 |

M5, selected using the training set, had the lowest test MSPR of the six. Its advantage over M3 was only 1.74%. Transaction 271 sold for NT\$1,175,000 per ping, compared with an M5 prediction of NT\$433,269. It accounted for 64.0% of total squared price error and 28.3% of squared log error. We retained all 83 cases. The median absolute error of NT\$42,566 per ping helps describe typical performance when one sale has such a large influence on RMSE.

## Conclusion and limitations

With house age, date, nearby convenience stores and coordinates held fixed, doubling MRT distance was associated with a 9.48% lower fitted unit price (95% HC3 interval for the decrease, 7.54% to 11.37%). The association remained negative in sensitivity checks for influential sales and nearby residual dependence. Building quality and floor level were unavailable and could confound the relationship. Our estimates describe historical sales in Xindian during 2012–2013. Predictive performance in later periods or other districts remains uncertain.

## Reproduction

From the repository root, run the validation script against the saved training and test files.

```bash
python -m pip install numpy pandas
python model_validation.py
```

The script checks the split against `data/cleaned_data.csv` and fits M0–M5 using the specifications in [Appendix A](Appendix_Model_Selection.md) with age centered as in [Appendix B](Appendix_Diagnostics.md). In the output CSVs, prices, RMSE and MAE use units of NT\$10,000 per ping. Multiply RMSE and MAE by 10,000 to obtain the NT dollar values shown above.

- [Model metrics](validation_output/table_validation.csv)
- [Predictions and errors for all 83 sales](validation_output/test_predictions.csv)
