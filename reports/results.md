# Results

Test period: 2025-04-28 to 2025-05-25 (28 days); simulated days: 28.

## Forecast accuracy (day-ahead, service hours)

| | MAE | RMSE | WAPE_% | Pinball | Coverage80_% | Peak_MAE |
|---|---|---|---|---|---|---|
| Seasonal naive | 6.47 | 11.76 | 50.54 | 2.24 | 77.44 | 10.57 |
| LightGBM | 4.50 | 8.06 | 35.10 | 1.43 | 78.13 | 7.55 |
| STGCN | 4.51 | 7.81 | 35.20 | 1.42 | 78.04 | 7.74 |

## Simulation (all simulated days, planning quantile q=0.9)

| | passengers | mean_wait_min | p95_wait_min | left_behind_% | unserved | crowded_trips_% | mean_peak_load_% | late_departures_% | trips |
|---|---|---|---|---|---|---|---|---|---|
| Uniform timetable | 1008576 | 10.1 | 36.2 | 8.6 | 932 | 18.0 | 52.0 | 0.0 | 7980 |
| Static peak timetable | 1008576 | 7.2 | 14.7 | 4.1 | 1340 | 11.6 | 52.0 | 6.3 | 7980 |
| Seasonal-naive driven | 1008576 | 6.5 | 15.6 | 2.2 | 2111 | 7.9 | 52.1 | 6.6 | 7980 |
| LightGBM driven | 1008576 | 6.3 | 15.0 | 1.7 | 708 | 6.9 | 52.2 | 7.0 | 7980 |
| STGCN driven | 1008576 | 6.3 | 15.2 | 1.8 | 557 | 6.9 | 52.2 | 7.3 | 7980 |
| Oracle (perfect forecast) | 1008576 | 6.3 | 15.3 | 1.7 | 634 | 6.7 | 52.2 | 7.3 | 7980 |

### Weekdays only

| | passengers | mean_wait_min | p95_wait_min | left_behind_% | unserved | crowded_trips_% | mean_peak_load_% | late_departures_% | trips |
|---|---|---|---|---|---|---|---|---|---|
| Uniform timetable | 677648 | 11.9 | 52.1 | 12.4 | 498 | 24.6 | 52.9 | 0.0 | 5415 |
| Static peak timetable | 677648 | 7.5 | 15.7 | 5.6 | 906 | 15.2 | 52.9 | 9.2 | 5415 |
| Seasonal-naive driven | 677648 | 6.6 | 15.9 | 2.7 | 1406 | 10.3 | 52.9 | 9.6 | 5415 |
| LightGBM driven | 677648 | 6.4 | 15.2 | 2.2 | 393 | 9.6 | 53.1 | 10.2 | 5415 |
| STGCN driven | 677648 | 6.4 | 15.6 | 2.3 | 394 | 9.7 | 53.1 | 10.8 | 5415 |
| Oracle (perfect forecast) | 677648 | 6.4 | 15.6 | 2.2 | 394 | 9.4 | 53.1 | 10.7 | 5415 |

### Offdays only

| | passengers | mean_wait_min | p95_wait_min | left_behind_% | unserved | crowded_trips_% | mean_peak_load_% | late_departures_% | trips |
|---|---|---|---|---|---|---|---|---|---|
| Uniform timetable | 330928 | 6.6 | 11.8 | 1.0 | 434 | 4.2 | 50.2 | 0.0 | 2565 |
| Static peak timetable | 330928 | 6.6 | 11.8 | 1.0 | 434 | 4.2 | 50.2 | 0.0 | 2565 |
| Seasonal-naive driven | 330928 | 6.4 | 15.1 | 1.1 | 705 | 2.7 | 50.2 | 0.1 | 2565 |
| LightGBM driven | 330928 | 6.2 | 14.5 | 0.7 | 315 | 1.1 | 50.3 | 0.0 | 2565 |
| STGCN driven | 330928 | 6.2 | 14.2 | 0.7 | 163 | 1.0 | 50.4 | 0.0 | 2565 |
| Oracle (perfect forecast) | 330928 | 6.2 | 14.6 | 0.7 | 240 | 1.1 | 50.4 | 0.0 | 2565 |

