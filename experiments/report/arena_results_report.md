# Arena Ergebnisse – Zusammenfassung

Diese Auswertung aggregiert alle vorhandenen Arena-JSON-Logs und zeigt Mittelwerte mit 95%-CI.

## Top-Zusammenfassung je Matchup
| matchup                                 |   winrate_p1_mean |   winrate_p1_ci_low |   winrate_p1_ci_high |   n_runs |   ev_per_hand_p1_mean |   ev_per_hand_p1_ci_low |   ev_per_hand_p1_ci_high |   avg_pot_per_hand_mean |
|:----------------------------------------|------------------:|--------------------:|---------------------:|---------:|----------------------:|------------------------:|-------------------------:|------------------------:|
| Deep_CFR vs CFR_Long                    |         0.493333  |         0.424191    |           0.562476   |        4 |             -0.583333 |                -9.87038 |                  8.70371 |                 39      |
| XGBoost_best vs LogisticRegression_best |         0.463182  |         0.436416    |           0.489948   |       11 |             -6.18182  |               -10.6239  |                 -1.73972 |                 35.3182 |
| model:cfr vs model:cfr                  |         0.410194  |         0.332327    |           0.488062   |        6 |            -31.2167   |               -65.6384  |                  3.20507 |                144.25   |
| model:cfr vs model:logreg               |         0.0840625 |         0.0746067   |           0.0935183  |        4 |            -86.875    |               -94.1936  |                -79.5564  |                224.25   |
| model:cfr vs model:xgb                  |         0.06275   |         0.0346187   |           0.0908813  |        5 |           -104.275    |              -111.138   |                -97.4118  |                 97.575  |
| model:cfr vs random                     |         0.697708  |         0.641612    |           0.753805   |        4 |             29.3854   |                16.9643  |                 41.8066  |                 32.1875 |
| model:deepcfr vs aggressive             |         0.98      |         0.98        |           0.98       |        4 |            113.167    |               113.167   |                113.167   |                246.833  |
| model:deepcfr vs cfr:multi              |         0.973333  |         0.973333    |           0.973333   |        1 |             87.6667   |                87.6667  |                 87.6667  |                 59.1667 |
| model:deepcfr vs model:cfr              |         0.83497   |         0.776642    |           0.893298   |       11 |             35.1121   |               -41.6394  |                111.864   |                538.8    |
| model:deepcfr vs model:logreg           |         0.865048  |         0.740279    |           0.989816   |        7 |           -486.743    |              -494.341   |               -479.145   |               1076.32   |
| model:deepcfr vs model:xgb              |         0.484806  |         0.465541    |           0.50407    |        6 |             -1.22778  |               -24.2598  |                 21.8043  |                 92.6111 |
| model:deepcfr vs model:xgboost          |         0.973333  |         0.973333    |           0.973333   |        4 |             87.6667   |                87.6667  |                 87.6667  |                 59.1667 |
| model:deepcfr vs random                 |         0.9815    |         0.975115    |           0.987885   |       12 |             82.55     |                79.9668  |                 85.1332  |                 52.0583 |
| model:deepcfr vs strategy:random        |         0.973333  |         0.973333    |           0.973333   |        1 |             87.6667   |                87.6667  |                 87.6667  |                 59.1667 |
| model:logreg vs model:cfr               |         0.66      |         0.66        |           0.66       |        1 |           -312.25     |              -312.25    |               -312.25    |                549.5    |
| model:logreg vs random                  |         0.9995    |         0.99852     |           1.00048    |        5 |             86.525    |                84.0296  |                 89.0204  |                 49.05   |
| model:xgb vs aggressive                 |         0.935     |         0.922348    |           0.947652   |        4 |             80.25     |                74.5147  |                 85.9853  |                 26.125  |
| model:xgb vs model:logreg               |         0.48675   |         0.475367    |           0.498133   |        4 |            -21.2      |               -39.4129  |                 -2.98711 |                  3.2    |
| model:xgb vs random                     |         0.993438  |         0.990721    |           0.996154   |        4 |             82.1562   |                81.4393  |                 82.8732  |                 16.9688 |
| model:xgboost vs model:logreg           |         0.004     |         0.000190445 |           0.00780956 |        5 |            -83.1667   |               -88.2453  |                -78.0881  |                 53.5833 |
| model:xgboost vs random                 |         0.47      |         0.47        |           0.47       |        1 |             -6.5      |                -6.5     |                 -6.5     |                 32      |
| random vs aggressive                    |         0.225     |         0.225       |           0.225      |        1 |            -42.75     |               -42.75    |                -42.75    |                 25      |
| random vs random                        |         0.481     |         0.481       |           0.481      |        1 |             -2.85     |                -2.85    |                 -2.85    |                 31.75   |
| random vs tight                         |         0.57      |         0.57        |           0.57       |        1 |              9        |                 9       |                  9       |                 39      |
| tight vs aggressive                     |         0.224444  |         0.197683    |           0.251205   |        3 |            -42.6667   |               -45.7829  |                -39.5505  |                 30.7222 |

## Diagramme
### Winrate P1 (±95% CI)
![Winrate P1 (±95% CI)](/Users/tiziangrossmann/Desktop/Studienarbeit/poker-algorithms/experiments/visualizations/arena/winrate_p1_ci.png)

### EV/Hand P1 (±95% CI)
![EV/Hand P1 (±95% CI)](/Users/tiziangrossmann/Desktop/Studienarbeit/poker-algorithms/experiments/visualizations/arena/ev_per_hand_p1_ci.png)

### EV/Hand Trend über Runs
![EV/Hand Trend über Runs](/Users/tiziangrossmann/Desktop/Studienarbeit/poker-algorithms/experiments/visualizations/arena/ev_per_hand_trend.png)
