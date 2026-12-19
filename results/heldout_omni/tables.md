## Accuracy (F1, micro-averaged over songs)

| condition | system | agnostic_onset_f1 | agnostic_onset_offset_f1 | aware_onset_f1 | aware_onset_offset_f1 |
|---|---|---|---|---|---|
| clean | e2e-nemotron | 0.0141 | 0.0012 | 0.0122 | 0.007 |
| clean | mod-nemotron | 0.0191 | 0.0032 | 0.0605 | 0.0552 |
| clean | modfilter-nemotron | 0.0134 | 0.0037 | 0.0806 | 0.0764 |
| clean | oracle-nemotron | 0.0216 | 0.0041 | 0.0833 | 0.0761 |

## Compute per excerpt (warm-up excluded)

| condition | system | runs | remote | wall_seconds | peak_ram_mb | mean_cpu_percent | peak_gpu_memory_mb | mean_gpu_percent | torch_peak_reserved_mb |
|---|---|---|---|---|---|---|---|---|---|
| clean | e2e-nemotron | 19 | True | 43.46 | 634.89 | 25.88 | 268.37 | 6.17 |  |
| clean | mod-nemotron | 19 | True | 148.28 | 1093.4 | 22.58 | 1075.75 | 6.07 | 856.0 |
| clean | modfilter-nemotron | 19 | True | 137.15 | 1126.21 | 16.44 | 1036.7 | 3.56 | 856.0 |
| clean | oracle-nemotron | 19 | True | 55.52 | 633.61 | 21.26 | 135.72 | 5.04 |  |

## Cost of separation (aware onset F1)

| transcriber | condition | oracle_f1 | mod_f1 | mod_cost | modfilter_f1 | modfilter_cost |
|---|---|---|---|---|---|---|
| nemotron | clean | 0.0833 | 0.0605 | 0.0228 | 0.0806 | 0.0027 |

## Song complexity vs agnostic onset F1 (clean)

| song | notes_per_second | max_polyphony | mean_polyphony | instrument_classes | e2e-nemotron_agnostic_onset_f1 | mod-nemotron_agnostic_onset_f1 | modfilter-nemotron_agnostic_onset_f1 | oracle-nemotron_agnostic_onset_f1 |
|---|---|---|---|---|---|---|---|---|
| Track01888 | 16.27 | 11 | 8.49 | 6 | 0.0113 | 0.0048 | 0.013 | 0.0088 |
| Track01904 | 13.2 | 14 | 8.77 | 3 | 0.0064 | 0.0033 | 0.0 | 0.0057 |
| Track01925 | 39.3 | 12 | 6.34 | 5 | 0.0195 | 0.0341 | 0.0319 | 0.0594 |
| Track01928 | 30.93 | 21 | 13.97 | 5 | 0.0155 | 0.0088 | 0.0088 | 0.0059 |
| Track01954 | 9.47 | 11 | 5.53 | 5 | 0.0 | 0.0 | 0.0 | 0.0 |
| Track01965 | 17.83 | 23 | 8.39 | 5 | 0.0 | 0.0137 | 0.0 | 0.0049 |
| Track01968 | 16.6 | 10 | 6.8 | 5 | 0.0185 | 0.0352 | 0.0304 | 0.0364 |
| Track01977 | 33.97 | 22 | 11.45 | 5 | 0.0272 | 0.0618 | 0.0072 | 0.0475 |
| Track01985 | 13.07 | 16 | 9.27 | 5 | 0.0073 | 0.012 | 0.0154 | 0.0167 |
| Track01987 | 9.9 | 11 | 6.38 | 4 | 0.0045 | 0.0072 | 0.0085 | 0.0 |
| Track02003 | 12.1 | 11 | 4.37 | 6 | 0.0077 | 0.0 | 0.0 | 0.0 |
| Track02014 | 14.3 | 12 | 8.44 | 5 | 0.0432 | 0.0131 | 0.0099 | 0.0144 |
| Track02020 | 12.27 | 9 | 4.94 | 5 | 0.0176 | 0.0256 | 0.0164 | 0.0287 |
| Track02030 | 21.53 | 13 | 7.48 | 6 | 0.0183 | 0.0218 | 0.0332 | 0.0103 |
| Track02051 | 14.0 | 6 | 3.96 | 5 | 0.0141 | 0.0399 | 0.0268 | 0.0204 |
| Track02053 | 13.97 | 12 | 4.03 | 4 | 0.0 | 0.0092 | 0.0 | 0.0217 |
| Track02063 | 9.33 | 16 | 9.05 | 5 | 0.0088 | 0.0025 | 0.0 | 0.0057 |
| Track02064 | 6.77 | 14 | 7.43 | 5 | 0.0 | 0.009 | 0.0 | 0.012 |
| Track02081 | 18.27 | 15 | 5.45 | 6 | 0.0048 | 0.0036 | 0.0 | 0.0 |
| Track02098 | 12.43 | 13 | 6.83 | 4 | 0.0117 | 0.0033 | 0.0129 | 0.0196 |
