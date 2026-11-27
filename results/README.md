# Results provenance

`reported.csv` transcribes the rounded test-set table in the supplied course draft. The archived panel notebook contains the original experiment output. It uses partial forward horizons near the end of 2021 and removes dates with zero positives. The archived run metadata records 64 LSTM and MLP units, while the supplied manuscript description specifies 128. The notebook includes a 128-unit model construction, so the metadata alone cannot establish which architecture actually produced the reported table.

The new runner writes a resolved configuration, input-reference checksums, split dates, prevalence, software versions, daily ranking metrics, summary metrics, and test labels and scores. Fitted runs also save the training scaler. LSTM runs save the best validation-loss model and the epoch history for each variant. Every generated run directory is local and ignored by Git. Use the `archive` protocol to inspect the historical date and label convention. The default seed, replacement sector mapping, and metric tie-breaking can change results even on the same dates.

## Verification on the local snapshot

Under the historical label convention, the regenerated 260-session momentum scores achieved mean daily ROC-AUC 0.507539 and Precision@10 0.612351 over 251 dates. Under the purged protocol, the same rule achieved 0.506970 and 0.621074 over 242 dates. The shared LSTM and both ablation variants passed one-epoch, two-session training and inference checks. Those checks validate the run path and produce no research performance estimate.

The complete-horizon baseline run produced a logistic ROC-AUC of 0.513202 and Precision@10 of 0.581405 across 242 test dates. Its output directory includes the exact sector table present at run time. The baseline methods use returns only, so subsequent sector corrections do not affect these scores.
