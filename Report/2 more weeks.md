# What I Would Do With 2 More Weeks

My failure analysis found two specific, explainable weaknesses in the model.
Here is exactly what I would do about each one, and why.

---

### Problem 1: The model is consistently wrong on Sundays and Mondays

My failure analysis showed Sunday's average error (1025.73) and Monday's
average error (1009.15) were nearly 3x higher than mid-week days like
Wednesday or Thursday (~370-385). The worst single case was Monday,
Feb 23 at midnight, where the model predicted 2775 pickups but the
actual was only 536 - a 417% miss.

**Why this happened:** My training set only covered 3 Sundays and 3
Mondays (Feb 1-21). That is not enough repetitions for the model to
reliably learn how these two days behave differently from the rest of
the week.

**What I would do:** Collect at least 2 more full weeks of data so the
model sees 5 Sundays and 5 Mondays instead of 3, giving it a much more
stable signal for weekend-to-weekday transition behavior. I would also
add an explicit "is_monday" or "days_since_weekend" feature, since
Monday appears to behave differently from typical weekdays in a way
that day_of_week alone may not be capturing strongly enough.

---

### Problem 2: The model struggles most during evening peak hours (5 PM-10 PM)

Hour 17 (5 PM) had the highest average error of any hour (1022.98),
with hours 18, 20, and 22 also appearing in the top 5 worst hours.

**Why this happened:** These are the hours with the most volatile,
fast-changing demand (rush hour, dinner time, late-night activity), so
even small real-world fluctuations translate into large absolute
errors - especially since my features (lag_1, lag_24, lag_168, rolling
averages) are all based on past pickup counts, with no information
about *why* demand might spike or dip on a given evening.

**What I would do:** Add weather data (rain, temperature) and a public
holiday/event flag. My failure analysis shows the model currently has
no way to anticipate demand shocks - it can only extrapolate from past
patterns - and evening hours are exactly when weather and events would
cause the biggest swings away from a "normal" pattern.