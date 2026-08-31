NYC Taxi Demand Forecasting Report (February 2026)

Predicting Next-Hour Taxi Pickups Using Yellow Taxi Trip Data

1. Project Brief

The earlier EDA task explored the NYC Taxi dataset and described what
happened in February 2026 (demand peaks, fare patterns, payment
behavior). This project moves a step further and builds a model that
predicts what will happen next: given the current hour, how many
taxi pickups should a driver or operator expect in the next hour?


2. Dataset


Source: NYC Taxi & Limousine Commission (TLC), Yellow Taxi trips
Primary period: February 2026 (full month, 672 hours)
Supporting period: January 25-31, 2026 (168 hours), used only to
give early-February hours enough history for week-based lag features
(explained in Section 3)
Granularity: Raw trip-level records were aggregated into
hourly pickup counts - the unit this entire project predicts on,
since the business question ("how many pickups next hour?") is a
citywide, hourly question rather than a per-trip one.



3. Feature Engineering

Each feature was chosen because of a pattern identified in the earlier
EDA report, not arbitrarily.

FeatureWhat it isWhy it should helphourHour of day (0-23)EDA found demand peaks sharply around 6 PM, so the hour of day is one of the strongest signals available.day_of_weekDay index (Mon=0...Sun=6)The EDA day-of-week × hour heatmap showed demand varies by weekday, not just by hour.is_weekend0/1 flagEDA found weekend fares and trip patterns differ from weekdays, so this lets the model separate the two regimes directly.lag_1Pickups 1 hour agoDemand changes gradually hour to hour, making the most recent hour a strong predictor of the next.lag_24Pickups 24 hours ago (same hour yesterday)Captures the repeating daily shape of demand (morning lull, evening peak).lag_168Pickups 168 hours (7 days) ago (same hour, same weekday, last week)Mirrors the project brief's own baseline logic and captures weekly cycles (e.g. Friday vs. Tuesday).rolling_avg_3Average of the previous 3 hoursSmooths short-term noise and captures whether demand is currently trending up or down.rolling_avg_24Average of the previous 24 hoursRepresents the general demand level for the past full day.

A note on lag_168 and data loss: computing a 7-day-ago lag for the
first week of February would normally require data from before the
dataset begins, which would force those rows to be dropped (168 rows,
25% of the dataset) due to missing values. Instead, we pulled in the
last 7 days of January (Jan 25-31) purely as lookback history. This let
every February hour - all 672 of them - get a valid lag_168 value
with zero rows lost, while still keeping training/testing scoped to
February only.


4. Naive Baseline

Before building any model, a simple common-sense baseline was built,
following the project brief's own logic: "the same hour, 7 days ago,
had X pickups, so guess X again." This reuses the lag_168 feature
directly as the prediction.

MetricValueRMSE1263.42MAE757.86

This is the benchmark every model below must beat.

(We also tested a daily-lag baseline, lag_24, instead of the
weekly-lag version, and found it performed noticeably worse - MAE
1124.87 vs. 757.86 - confirming that weekly demand cycles are a
stronger signal in this data than simple day-to-day repetition.)


5. Train/Test Split

Following the project brief's own example (train on the first ~3
weeks, test on the last week), the split was applied to February as
follows:


Train: February 1-21, 2026 (504 hours, 75%)
Test: February 22-28, 2026 (168 hours, 25%)


The split is chronological, not random, because this is time-series
data. A random split would let the model train on hours that come
after some of its test hours - effectively letting it see the future
before being asked to predict it, which a real taxi operator never has.


6. Modeling and Evaluation

Two models were trained on the same features and evaluated using RMSE
and MAE only, as required.

ModelRMSEMAEBeats Baseline?Naive Baseline1263.42757.86-Linear Regression882.37640.91✅ YesRandom Forest946.30653.08✅ Yes

Both models beat the naive baseline. Linear Regression performed
slightly better than Random Forest on both metrics - a result worth
noting, since Random Forest is often expected to outperform a simpler
linear model. A likely explanation is that with only one month of
training data, the relationships between our features (mostly lags and
calendar fields) and pickup demand are close to linear and consistent,
leaving little room for Random Forest's ability to model non-linear
interactions to pay off - while its extra flexibility may instead be
picking up some noise from the limited training set.


7-8. Failure Analysis

Analyzing the best-performing model (Linear Regression), we looked for
where its errors were largest and whether those errors followed a
pattern.

Finding 1: The model is consistently wrong on Sundays and Mondays

DayAverage Absolute ErrorSunday1025.73Monday1009.15Tuesday894.81Saturday423.95Wednesday384.34Friday380.32Thursday368.06

Sunday and Monday errors are roughly 2.7x higher than mid-week
days. The single worst prediction in the test set was Monday,
February 23 at midnight, where the model predicted 2775 pickups but
the actual count was only 536 - a 417% miss.

Likely cause: the training set (Feb 1-21) contained only 3 Sundays
and 3 Mondays - not enough repetitions for the model to reliably learn
how these two days differ from the rest of the week.

Finding 2: The model struggles most during evening peak hours

HourAverage Absolute Error17 (5 PM)1022.9818 (6 PM)989.8620 (8 PM)974.6022 (10 PM)968.977 (7 AM)960.84

Likely cause: these are the hours with the most volatile,
fast-changing demand (rush hour, dinner time, late-night activity).
Since all of our features are derived purely from past pickup counts,
the model has no way to anticipate demand shocks - it can only
extrapolate from historical patterns, which breaks down precisely when
real-world conditions (weather, events) cause demand to deviate from
the norm.


9. What I Would Do With 2 More Weeks

Problem 1: Sunday/Monday errors

With only 3 Sundays and 3 Mondays in training, the model lacks a
reliable signal for how these days behave. With 2 more weeks of data,
the model would see 5 Sundays and 5 Mondays instead of 3 - a much
more stable basis for learning weekend-to-weekday transition behavior.
I would also add an explicit is_monday or days_since_weekend
feature, since Monday appears to behave differently from typical
weekdays in a way day_of_week alone may not capture strongly enough.

Problem 2: Evening peak-hour errors

The model currently has no information about why demand might spike
or dip on a given evening - it only extrapolates from past counts. With
2 more weeks, I would add weather data (rain, temperature) and a
public holiday/event flag, since my failure analysis shows the
model's blind spot is exactly in anticipating demand shocks, and
evening hours are when weather and events would cause the largest
swings away from a "normal" pattern.


10. Conclusion

This project built an end-to-end hourly taxi demand forecasting
pipeline: data preparation, justified feature engineering, a naive
baseline, two trained models, and a structured failure analysis. Both
Linear Regression and Random Forest beat the naive baseline, with
Linear Regression performing best (MAE: 640.91 vs. baseline's 757.86).
The failure analysis identified two specific, data-backed weaknesses -
weak weekend/Monday performance due to limited day-of-week repetitions,
and weak evening-hour performance due to the absence of external demand
drivers like weather or events - both of which directly inform the
proposed next steps for improving the model.