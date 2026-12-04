# EHR synthetic-data audit

This example audits a generated EHR cohort against its source-side mock cohort. It requires PostgreSQL: the JSON input is normalized into the canonical relational schema first and each attack reads its records back from the database. The repository does not include the simulation sample or its lineage answer key.

## Set up the database

Install the project and the optional text-embedding dependencies:

```bash
python -m pip install -e '.[synthetic]'
```

Start the project PostgreSQL container or set `LEAKPRO_DATABASE_URL` to a PostgreSQL database you control. The default local connection is `postgresql+psycopg2://leakpro@127.0.0.1:5432/ehr`.

Create the schema and load a simulation sample supplied separately:

```bash
leakpro-ehr init-db
leakpro-ehr load-db --data-dir /path/to/simulation_sample
```

`load-db` replaces the database contents. Use the intended project database and retain the input sample in a controlled location; it contains evaluation-only lineage files.

## Run the audit

```bash
leakpro-ehr run \
  --data-dir /path/to/simulation_sample \
  --source postgres \
  --output-dir output_ehr
```

The database holds the attack-visible canonical records. `--data-dir` is still required for evaluation-side lineage and matched-control artifacts; the attack code does not receive those files.

For notebook/framework runs that rely on automatic sample discovery, set `LEAKPRO_EHR_DATA_DIR` to the external sample directory. Data-dependent integration checks skip when that variable and a discoverable sample are absent. PostgreSQL integration checks require `LEAKPRO_TEST_DATABASE_URL` to name a dedicated disposable test database; they never use `LEAKPRO_DATABASE_URL` implicitly.

## Patient-level aggregation experiment

The audit keeps the original structural-only aggregation as a comparison and uses a multimodal patient table as the primary aggregation result. One row is retained for every patient in each cohort, including records with incomplete dates or empty text.

- Section text is encoded with pooled character and word TF-IDF vocabularies. Vectors are averaged within each note and then across notes, so long notes do not receive more weight just because they contain more sections.

- Visit-event channels (contact type, section heading, clinician profession, and event volume) are fitted on both cohorts together and interpolated at fixed positions along each patient's relative history. Absolute calendar dates are excluded from this view because the two cohorts occupy different year ranges.

- Existing structural patient features are included as a third modality. Each modality is row-normalised and receives equal weight before linkage.

- The uncompressed patient table is the reference. PCA and Gaussian-copula results are compared against it; a lower linkage score means this representation discarded evidence, not that privacy is proven.

The experiment is a first patient-level privacy measure for the specified representations. It does not claim that every possible EHR field or temporal model has been tested. Results record feature dimensions, vectorizer sizes, temporal coverage, and transform settings for review and reproduction.

The framework integration is configured in [`audit.yaml`](audit.yaml). It uses the same PostgreSQL-backed EHR engine and can be launched through `LeakPro` after the database is loaded. The framework handler locates a `simulation_*` evaluation sample beside the checkout by default; the CLI instead accepts an explicit `--data-dir`.
