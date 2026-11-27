# Data snapshot

The two local folders contain identical copies of the 494 stock price CSVs. The benchmark was copied from the Git checkout to the data workspace. The model requires this layout under the provided `--data` path.

```text
data/
  raw/^GSPC.csv
  raw/fmp_prices_494/<symbol>.csv
  reference/universe.csv
  reference/prices_sha256.csv
```

The historical FMP stock files and the local S&P 500 benchmark each contain `Date,Close` observations for 1,259 trading sessions from January 3, 2017 through December 31, 2021. The old FMP downloader saved the endpoint's `close` field. The local files contain no adjustment metadata, so the manuscript's adjusted-close description has not been independently verified. The benchmark uses price-index levels. The loader checks each file's checksum, calendar, and price validity. For another checkout, copy the exact verified snapshot from either local folder into the layout above. Raw provider files are excluded from Git pending confirmation of redistribution rights.

The archived draft describes a December 20, 2021 snapshot of 505 starting tickers, screened for complete coverage. Its stated exclusions are AMCR, CARR, CDAY, CTVA, DOW, FOXA, INFO, IR, MRNA, OGN, and OTIS. The old data-preparation script instead names January 1, 2022 as its snapshot date. The fixed roster used here was checked against the local 494-symbol list and price files. Tickers are stored using the price provider's historical aliases and share-class spelling.

The original per-ticker FMP sector responses were unavailable as a complete local table. Each row of the replacement table records its origin. The mapping uses the local GICS snapshot where it covers the ticker and manually assigned historical classifications elsewhere. Counts can differ from the FMP sector counts in the draft. The audit prints the counts used by the current model.
