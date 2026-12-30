# ECE225A_CWmin_estimation
ECE 225A final project code : Contention window estimation 

Simulates four Wi-Fi stations that share a channel with CSMA/CA. Station 4 is greedy: it uses a smaller CW_min than the others, and so gets most of the throughput.

Needs Python 3 with NumPy, plus matplotlib for the throughput graph.

```
python cwmin_main.py                    # greedy station with CW_min 2, others 31
python cwmin_main.py --greedy-cwmin 31  # no greedy station, all equal
python cwmin_main.py --seed 1           # repeatable run
python cwmin_main.py --no-plot          # only the text output
python -m pytest                        # checks
```

Every run writes its transmissions to logs.txt.

## CW_min estimation

```
python cwmin_estimation.py              # estimate all stations and flag the greedy one
python cwmin_estimation.py --time 60000 # monitor for 60 s instead of 10 s
python cwmin_estimation.py --sweep      # accuracy for CW_min 2 to 31
python cwmin_estimation.py --compare    # compare three distance measures
```

The backoffs of each station are compared with the PMF that every CW_min from 2 to 31 would give, using Bianchi's model and the Jensen-Shannon divergence. The closest one is the estimate. Stations with fewer than 75 backoffs are not judged.

![Estimated against true CW_min](cwmin_estimation.png)

![Accuracy of the three distance measures](cwmin_comparison.png)
