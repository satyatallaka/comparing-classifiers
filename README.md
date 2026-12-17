# Comparing classifiers for bank marketing

I compared KNN, logistic regression, a decision tree, and SVM to see how well they
identify clients who subscribe to a term deposit. The aim is to help a bank use
its calling time more effectively, not to make lending or eligibility decisions.

**[Read the full notebook with results](notebooks/comparing_classifiers.ipynb).**

## What I found

**Accuracy alone was not a useful guide.** The majority-class baseline was 93.6%
accurate in the earlier development period. On the later test period, its accuracy
fell to 69.2%. The default client-only logistic regression and SVM matched that
test accuracy while identifying no subscribers at their normal decision thresholds.

**The response rate changed a lot over time.** It was 6.4% in development and 30.8%
in the later test period. A random split would mix these periods. I kept the
date order so this change would remain visible.

**The CV-selected tree was not a dependable winner.** It had the highest mean
cross-validation average precision (AP), but only a small advantage over logistic
regression. It found just 166 of the 2,539 later-period subscribers at its default
threshold. Its ROC-AUC of 0.478 also showed weak overall ranking on those contacts.

**Logistic regression was the strongest candidate on the later-period test.**
That is useful evidence for a follow-up comparison, not independent confirmation
of a new model selected after seeing the test results.

## Default comparison

The first stage uses only age, job, marital status, education, credit-default
status, housing-loan status, and personal-loan status. All models use the same
preprocessing and chronological split.

| Model | Training accuracy | Test accuracy | Test AP | Test subscriber recall |
|---|---:|---:|---:|---:|
| Majority baseline | 93.6% | 69.2% | 0.308 | 0.0% |
| Logistic regression | 93.6% | 69.2% | 0.366 | 0.0% |
| KNN | 93.7% | 69.0% | 0.338 | 4.3% |
| Decision tree | 94.9% | 67.4% | 0.329 | 8.8% |
| SVM | 93.6% | 69.2% | 0.351 | 0.0% |

The notebook also compares fit times. Logistic regression and the tree fitted in
well under a second, while SVM took tens of seconds on this machine. KNN had a
short fit time, but much of its cost comes during prediction. These are single-run
measurements, not a general speed ranking for every dataset or machine.

## Additional inputs and tuning

I then added contact details, previous-campaign history, and economic context.
Call duration stays excluded because it is not known when deciding whom to call.

I used three expanding-window CV folds on a fixed 16,000-row development sample,
with earlier rows used to predict later ones. Grid search selected settings by
**average precision**, not test accuracy. Preprocessing was fitted inside each
fold. Each selected model was then refitted on all 32,940 development records.

| Model | Mean CV AP | Later test AP | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Decision tree, CV-selected | 0.085 | 0.373 | 55.0% | 6.5% | 0.117 |
| Logistic regression | 0.083 | 0.525 | 58.9% | 33.8% | 0.430 |
| KNN | 0.079 | 0.437 | 58.8% | 16.8% | 0.261 |
| SVM | 0.068 | 0.280 | 34.3% | 95.0% | 0.504 |

A constant ranking had mean CV AP of about **0.074** and later test AP of
**0.308**. AP depends on the subscription rate, so results from different periods
should not be compared without that context. The tree's small CV advantage was
much smaller than the variation across folds.

The selected settings were:

- KNN: 5 neighbors, distance weighting.
- Logistic regression: `alpha=0.1`, no class weighting, 2,000-iteration limit.
- Decision tree: depth 6, minimum leaf size 1, no class weighting.
- SVM: RBF kernel, `C=0.1`, balanced class weights.

In scikit-learn 1.10, logistic regression uses `alpha`; 0.1 is equivalent to the
older `C=10`. SVM still uses `C`. The notebook includes both the untuned
extended-input CV scores and the tuned scores, so the change in inputs is not
mistaken for a benefit from tuning alone.

AP summarizes precision across recall levels. It is not accuracy or a guaranteed
conversion rate. Precision measures how many flagged contacts subscribe; recall
measures how many subscribers are found. SVM's high recall here came with weak
ranking quality and many false positives.

![Later-period classifier evaluation](images/classifier_evaluation.png)

## What this could mean for a calling list

In a fixed illustration using the CV-selected tree, its top-ranked 10% of test
contacts contained **479 subscribers among 824 contacts**. That is 58.1% precision,
18.9% of all test subscribers, and about 1.89 times the response rate of random
ordering in the same period.

This is an offline result. It does not show that the bank would get the same
response rate, save a particular amount, or earn more profit in a future campaign.
The model's default yes/no threshold also missed most subscribers, so the ranking
and the decision threshold should not be treated as the same thing.

For interpretation, the tuned logistic model assigned cellular contact about
**1.37 times the model odds** of telephone contact, with other inputs held fixed.
Another contact in the current campaign was associated with about **3.2% lower
model odds**. Odds are not probabilities, and these regularized associations do
not show that changing the channel or making another call causes those outcomes.

## What I would recommend

1. **Do not deploy the CV winner yet.** Run another forward-looking check on a
   recent campaign before choosing a production model.
2. **Compare logistic regression and the smaller tree again.** The later-period
   results make logistic regression worth carrying into that evaluation.
3. **Choose a calling budget using real capacity and costs.** Look at precision,
   subscriber recall, and lift together rather than accuracy or recall alone.
4. **Verify input availability.** Keep duration out and check the release dates
   of economic indicators, including any later revisions.
5. **Monitor changes and review client-group performance.** Check consent and
   contact-frequency rules before any pilot.

## Data and preparation

The supplied paper describes 17 campaigns. The file used here is the
**41,188-row `bank-additional-full.csv`** version with 20 inputs and one outcome.
After removing 12 exact repeated rows, 41,176 remained: 32,940 earlier records for
development and 8,236 later records for testing.

I retained `unknown` as a categorical label, rather than deleting those records.
For extended inputs, `pdays=999` becomes a missing day count plus a
previous-contact flag. Imputation and standardization use training data only.
Categorical fields are one-hot encoded, with unseen levels handled explicitly.

The source says the file is date-ordered, but it does not provide complete
timestamps or client/campaign identifiers. The split reduces look-ahead from
mixing periods; it does not guarantee independent clients or fully point-in-time
economic data. The search uses a limited sample and grid, so it does not establish
the globally best classifier. No causal effects or statistical significance are
claimed from the coefficients.

## Run locally

This notebook was run with Python 3.14 and the versions in `requirements.txt`.
From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [course starter archive](https://mo-pcco.s3.us-east-1.amazonaws.com/BH-PCMLAI-R2-Master-EMCODE/module17/module17_starter.zip)
or use the additional-data archive from [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing).
Place `bank-additional-full.csv` in this repository's `data` directory. Do not
substitute `bank-full.csv` or the smaller random sample. If the file is elsewhere,
set `BANK_CSV` to its absolute path.

Run all cells in a notebook editor using this environment, or use:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from traitlets.config import Config

path = Path("notebooks/comparing_classifiers.ipynb")
notebook = nbformat.read(path, as_version=4)
config = Config()
config.KernelManager.transport = "ipc"
client = NotebookClient(
    notebook, kernel_name="python3", timeout=900, config=config,
    resources={"metadata": {"path": str(path.parent.resolve())}},
)
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
PY
```

This refreshes the notebook outputs and figures and saves a local results summary
under the ignored `data` directory. Models run sequentially. The seed is 42.

The input file's SHA-256 is:

```text
233e260d5d1d506a2c10381da5b8c2f75f2c08d1b373ca7b825e39ebe1bd30df
```

## Files and sources

- `notebooks/comparing_classifiers.ipynb`: Problems 1-11, results, and discussion.
- `images/`: the two figures generated by the notebook.
- `requirements.txt`: the analysis and execution dependencies.
- Raw data, the course paper, and the starter notebook are not redistributed.
- [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing).
- Moro, S., Cortez, P., and Rita, P. (2014). *A Data-Driven Approach to Predict the
  Success of Bank Telemarketing*.
  [DOI: 10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001).
- Moro, S., Laureano, R., and Cortez, P. (2011). *Using Data Mining for Bank Direct
  Marketing: An Application of the CRISP-DM Methodology*, supplied with the course.
