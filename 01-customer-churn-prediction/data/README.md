# IBM Telco Customer Churn

[Project overview](../README.md) · [Input examples](../examples/)

Use the [CSV in IBM Labs' archived example](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). Its [repository](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d) displays an Apache-2.0 license. This project leaves the raw file out of Git and makes no separate redistribution claim for the data. Review upstream terms before redistributing it.

## Download for a fresh checkout

From the project root, run the guarded download below or use **Download raw file** on the CSV page. Keep the original filename and bytes.

```powershell
$source = 'https://raw.githubusercontent.com/IBM-Labs'
$project = 'telco-customer-churn-on-icp4d'
$name = 'Telco-Customer-Churn.csv'
$csv = Join-Path .\data $name
if (-not (Test-Path -LiteralPath $csv)) {
    $uri = "$source/$project/master/data/$name"
    Invoke-WebRequest -Uri $uri -OutFile $csv
}
Get-FileHash -LiteralPath $csv -Algorithm SHA256
```

The local experiment used 970,457 bytes with SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`. Investigate differences before comparing runs. Line endings alone can alter a checksum.

## Prediction inputs

1. Copy the [JSON example](../examples/customer.json) for one customer or the [CSV example](../examples/customers.csv) for a batch. Save as UTF-8.
2. Provide the 19 features using exact, case-sensitive field names and values. Leave out `Churn`. Use a unique header and the same number of fields in every CSV row.
3. Supply a nonblank, single-line text `customerID` or omit the column. JSON also accepts integer IDs. Use text to preserve leading zeroes. CSV export rejects IDs beginning with `=`, `+`, `-` or `@` after leading whitespace to avoid spreadsheet formulas.
4. Use a flat JSON object with unique keys. Nonfinite numbers are invalid. Blank or null total charges are permitted only at zero tenure.
5. Run the [prediction commands](../README.md#3-score-customers). The output contains probability, a 0 or 1 decision and a risk tier. If supplied, the ID is returned first.

## Data contract

| Fields | Meaning and checks |
|---|---|
| `customerID` | Required and unique in training. Optional passthrough in prediction. Excluded from fitting. |
| `Churn` | No maps to 0 (5,174 rows), Yes to 1 (1,869 rows). Excluded at prediction time. |
| `tenure`, `MonthlyCharges`, `TotalCharges` | Nonnegative months and billing amounts. Tenure is integral. Only zero-tenure records may have blank total charges. |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Demographic and household fields. SeniorCitizen uses 0 or 1. Review demographic effects before operational use. |
| `PhoneService`, `MultipleLines` | A missing phone subscription requires the category No phone service. |
| `InternetService` | DSL, Fiber optic or No. Each add-on must agree with the subscription. |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection` | Use Yes or No with an internet subscription and No internet service otherwise. |
| `TechSupport`, `StreamingTV`, `StreamingMovies` | The same internet subscription rules apply. |
| `Contract`, `PaperlessBilling`, `PaymentMethod` | Subscription term, billing choice and payment channel. |

See [config.py](../src/config.py) for exact case-sensitive values. [data_loader.py](../src/data_loader.py) expects 7,043 rows and 21 columns in training. The loader rejects duplicates, malformed numbers, inconsistent service states and schema drift. It converts whitespace in total charges into missing values. All 11 affected accounts have zero months of tenure, so zero accrued charges is an explicit modeling assumption. The fitted pipeline handles imputation. Eight affected records are in training and three in the holdout.

This sample supports education and reproducible comparisons. It cannot establish a future churn rate or the effect of an incentive. Use the [synthetic input examples](../examples/) for CLI demonstrations.
