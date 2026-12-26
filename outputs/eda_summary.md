# Bank Marketing Data Quality and EDA Summary

- Original shape: 41,188 rows and 21 columns.
- Shape after duplicate removal: 41,176 rows.
- Missing values: 0.
- Duplicate rows found: 12.
- Target distribution: {'no': 36548, 'yes': 4640}.

## Duplicate policy

The original CSV is not changed. Exact duplicate rows are removed from copies used for training and EDA, keeping the first occurrence.

## Unknown-value strategy

'unknown' is kept as its own categorical value. It is not silently treated as missing, because that can mean the source did not record the category rather than that the answer is genuinely unavailable.

## Important observations

- The subscription target is uneven: 'no' records are much more common than 'yes' records.
- Exact duplicate rows should be removed consistently so they do not receive extra influence.
- Average age in the duplicate-cleaned data is 40.0 years.
- The most common job category is 'admin.' (10,419 customers).
- In the duplicate-cleaned data, about 11.3% of customers have a 'yes' subscription outcome.
- Among job categories with a meaningful number of records, 'student' has the highest subscription rate (31.4%).
- A previous campaign outcome of 'success' is associated with a much higher observed subscription rate (65.1%). This is association, not proof that the previous outcome caused the result.
- The median number of campaign contacts is 2.0 for 'no' and 2.0 for 'yes' in this dataset.

## Balance distribution

A balance distribution graph is not possible for this `bank-additional-full.csv` dataset because it has no `balance` column. No substitute or fake balance graph was created.
