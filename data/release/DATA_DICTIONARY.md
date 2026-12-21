# DeepRecover processed data

R0 (sw) covers Yunnan and Sichuan. R4 (cap) covers New South Wales and Victoria. Each primary sample has one index fire, IGBP classes 1–5, a 6-month landmark, and a recovery threshold of 0.90. R4 is sampled without replacement at up to 300 pixels per fire, seed 42. The weather subset removes all-weather-missing pixels after sampling. Join files by region and pixel_id, never by row number across subsets.

## Cohort parquet

- pixel_id is the MODIS grid key. x and y are integer grid indices. latitude and longitude are in degrees. province is the historical R0 region code. LC_Type1 is previous-year IGBP. burn is burn day of year and t0 is YYYYMM. event_id identifies connected fire pixels within the region. seq_row is the zero-based row in the matching array. original_row in R4 points into the uncapped source. weather_missing flags missing standardized weather throughout.
- elevation (m), slope (degrees), asin and acos (sine and cosine of aspect), dNBR (pre-fire three-month median NBR minus minimum over months +1 and +2).
- event_type 1 is observed recovery, 2 is prior reburn and 0 is other censoring. tau is the positive month after the landmark through 60. Both 0 and 2 censor the single-event analysis. Recovery uses the third qualifying valid month. onset_month is the first qualifying month for description only. For 36-month training, later events censor at 36.
- selection parquet contains recovered, reburn (any qualifying reburn through December 2025), before (event type 2), after (reburn after observed recovery). Neither outcome nor selection information belongs in predictors. A residual category comprises other follow-up reburn. R4 missing corresponds to weather_missing.
- folds CSV records the frozen spatial fold (0–4), approximate 50 km block, connected component of blocks and events and temporal partition. Only R0 uses temporal transfer. recal_splits.csv lists calibration fire IDs for each region, percentage and seed. The complement within R4 or the R0 test period forms the held-out sample.

## Arrays and features

seq and mask NPY arrays have axes pixel, month (−36 through −1 and +1 through +6), channel. Mask True means missing. Channels in order are NDVI, NIRv, NBR, NDVI divided by its pre-fire same-month median, temperature, precipitation, surface soil water, VPD, month sine, month cosine, and signed month offset. Weather is standardized using each pixel's own pre-fire mean and SD. Calendar and offset columns have no physical units. Never replace the mask via a zero-value test.

Features parquet uses unscaled training inputs. ndvi_mean, ndvi_trend (per month), ndvi_amp, ndvi_cv and nirv_mean summarize the pre-fire window. min_ratio and min_month describe the post-fire minimum. R6 and R_slope measure the landmark ratio and three-month slope. nirv_ratio uses the same calendar baseline. rain_anom (mm), temp_anom (°C), vpd_max (kPa) and soil (volumetric fraction) summarize the first six months. aspect_sin/cos, fire_sin/cos, fire_year and igbp1–igbp5 encode aspect, month, year and land cover. Terrain and dNBR follow cohort definitions. Missing values remain null or NaN. Fit preprocessing only in the training partition. The weather-subset features, selection and folds are obtained by filtering the capped files by pixel_id.
