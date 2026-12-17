PY := .venv/bin/python
NB := .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=retail-price-elasticity

.PHONY: setup sql export checks estimate validate substitution simulate report figures readme notebooks test app analysis all clean

setup:          ## create venv + install (pinned)
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . \
	  && .venv/bin/python -m ipykernel install --sys-prefix --name retail-price-elasticity

sql:            ## run sql/01-05 on BigQuery (BQ_PROJECT=<gcp project>, default ad-incrementability; ~17 GB scanned)
	$(PY) scripts/run_sql.py

export:         ## download marts to data/*.parquet
	$(PY) -m elasticity.export

checks:         ## automated assertions + balance table on the exported marts
	$(PY) -m elasticity.data_checks

estimate:       ## P3 stacked event-study PPML, all segments (~30 s)
	$(PY) -m elasticity.did_estimator

validate:       ## P4 pre-trends, stockpiling, placebos, SUTVA audit (~1 min)
	$(PY) -m elasticity.validation

substitution:   ## P5 cross-price elasticity + leakage
	$(PY) -m elasticity.substitution

simulate:       ## P6 Monte Carlo profit simulator + playbook
	$(PY) -m elasticity.profit_simulator

report:         ## collect every headline number into reports/metrics.json
	$(PY) -m elasticity.report

figures:        ## README charts -> assets/
	$(PY) -m elasticity.figures

readme:         ## render README.md + reports/interview_prep.md from templates/ and metrics.json
	$(PY) -m elasticity.readme

notebooks:
	$(NB) notebooks/01_eda_and_shocks.ipynb
	$(NB) notebooks/02_results_charts.ipynb

test:
	.venv/bin/pytest -q

app:
	.venv/bin/streamlit run app/streamlit_app.py

analysis: checks estimate validate substitution simulate report figures readme   ## everything after BigQuery (offline)

all: sql export analysis test notebooks

clean:
	rm -rf reports/results assets/*.png reports/metrics.json
