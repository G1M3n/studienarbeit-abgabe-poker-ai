# Arena Aggregat-Zusammenfassung


## Pro Matchup – Winrate P1 (Mittelwert ± 95% CI)

| matchup                                 |      mean |      ci_low |    ci_high |   n |
|:----------------------------------------|----------:|------------:|-----------:|----:|
| Deep_CFR vs CFR_Long                    | 0.493333  | 0.424191    | 0.562476   |   4 |
| XGBoost_best vs LogisticRegression_best | 0.463182  | 0.436416    | 0.489948   |  11 |
| model:cfr vs model:cfr                  | 0.410194  | 0.332327    | 0.488062   |   6 |
| model:cfr vs model:logreg               | 0.0840625 | 0.0746067   | 0.0935183  |   4 |
| model:cfr vs model:xgb                  | 0.06275   | 0.0346187   | 0.0908813  |   5 |
| model:cfr vs random                     | 0.697708  | 0.641612    | 0.753805   |   4 |
| model:deepcfr vs aggressive             | 0.98      | 0.98        | 0.98       |   4 |
| model:deepcfr vs cfr:multi              | 0.973333  | 0.973333    | 0.973333   |   1 |
| model:deepcfr vs model:cfr              | 0.83497   | 0.776642    | 0.893298   |  11 |
| model:deepcfr vs model:logreg           | 0.865048  | 0.740279    | 0.989816   |   7 |
| model:deepcfr vs model:xgb              | 0.484806  | 0.465541    | 0.50407    |   6 |
| model:deepcfr vs model:xgboost          | 0.973333  | 0.973333    | 0.973333   |   4 |
| model:deepcfr vs random                 | 0.9815    | 0.975115    | 0.987885   |  12 |
| model:deepcfr vs strategy:random        | 0.973333  | 0.973333    | 0.973333   |   1 |
| model:logreg vs model:cfr               | 0.66      | 0.66        | 0.66       |   1 |
| model:logreg vs random                  | 0.9995    | 0.99852     | 1.00048    |   5 |
| model:xgb vs aggressive                 | 0.935     | 0.922348    | 0.947652   |   4 |
| model:xgb vs model:logreg               | 0.48675   | 0.475367    | 0.498133   |   4 |
| model:xgb vs random                     | 0.993438  | 0.990721    | 0.996154   |   4 |
| model:xgboost vs model:logreg           | 0.004     | 0.000190445 | 0.00780956 |   5 |
| model:xgboost vs random                 | 0.47      | 0.47        | 0.47       |   1 |
| random vs aggressive                    | 0.225     | 0.225       | 0.225      |   1 |
| random vs random                        | 0.481     | 0.481       | 0.481      |   1 |
| random vs tight                         | 0.57      | 0.57        | 0.57       |   1 |
| tight vs aggressive                     | 0.224444  | 0.197683    | 0.251205   |   3 |

## Pro Matchup – EV/Hand P1 (Mittelwert ± 95% CI)

| matchup                                 |        mean |     ci_low |    ci_high |   n |
|:----------------------------------------|------------:|-----------:|-----------:|----:|
| Deep_CFR vs CFR_Long                    |   -0.583333 |   -9.87038 |    8.70371 |   4 |
| XGBoost_best vs LogisticRegression_best |   -6.18182  |  -10.6239  |   -1.73972 |  11 |
| model:cfr vs model:cfr                  |  -31.2167   |  -65.6384  |    3.20507 |   6 |
| model:cfr vs model:logreg               |  -86.875    |  -94.1936  |  -79.5564  |   4 |
| model:cfr vs model:xgb                  | -104.275    | -111.138   |  -97.4118  |   5 |
| model:cfr vs random                     |   29.3854   |   16.9643  |   41.8066  |   4 |
| model:deepcfr vs aggressive             |  113.167    |  113.167   |  113.167   |   4 |
| model:deepcfr vs cfr:multi              |   87.6667   |   87.6667  |   87.6667  |   1 |
| model:deepcfr vs model:cfr              |   35.1121   |  -41.6394  |  111.864   |  11 |
| model:deepcfr vs model:logreg           | -486.743    | -494.341   | -479.145   |   7 |
| model:deepcfr vs model:xgb              |   -1.22778  |  -24.2598  |   21.8043  |   6 |
| model:deepcfr vs model:xgboost          |   87.6667   |   87.6667  |   87.6667  |   4 |
| model:deepcfr vs random                 |   82.55     |   79.9668  |   85.1332  |  12 |
| model:deepcfr vs strategy:random        |   87.6667   |   87.6667  |   87.6667  |   1 |
| model:logreg vs model:cfr               | -312.25     | -312.25    | -312.25    |   1 |
| model:logreg vs random                  |   86.525    |   84.0296  |   89.0204  |   5 |
| model:xgb vs aggressive                 |   80.25     |   74.5147  |   85.9853  |   4 |
| model:xgb vs model:logreg               |  -21.2      |  -39.4129  |   -2.98711 |   4 |
| model:xgb vs random                     |   82.1562   |   81.4393  |   82.8732  |   4 |
| model:xgboost vs model:logreg           |  -83.1667   |  -88.2453  |  -78.0881  |   5 |
| model:xgboost vs random                 |   -6.5      |   -6.5     |   -6.5     |   1 |
| random vs aggressive                    |  -42.75     |  -42.75    |  -42.75    |   1 |
| random vs random                        |   -2.85     |   -2.85    |   -2.85    |   1 |
| random vs tight                         |    9        |    9       |    9       |   1 |
| tight vs aggressive                     |  -42.6667   |  -45.7829  |  -39.5505  |   3 |