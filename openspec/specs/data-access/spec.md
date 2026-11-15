# data-access Specification

## Purpose
Defines how query molecules and labelled reference spectra are read from the competition parquet files without exhausting memory on the shared machine.

## Requirements

### Requirement: Queries per molecule
The test file SHALL be read as one query per `molecule_id` holding all of that molecule's spectra, in first-appearance order.

#### Scenario: Visible test file
- **WHEN** the visible `test.parquet` is read
- **THEN** it yields 400 queries with 1,213 spectra in total, all with one of the ten test adducts

### Requirement: Streamed references
Reference spectra SHALL be streamed from `train.parquet` in record batches with only the needed columns, filterable by library, ionisation mode, maximum |precursor_error_ppm| and excluded folds. Training rows SHALL carry the id `train:<row index>`.

#### Scenario: Filters applied
- **WHEN** references are requested for positive mode, |ppm| <= 10, excluding fold 0
- **THEN** every yielded spectrum is positive, within 10 ppm and outside fold 0

### Requirement: Adduct arithmetic
Neutral mass and precursor m/z SHALL be converted with monoisotopic element masses and electron mass for the ten test adducts.

#### Scenario: Labelled reference spectra
- **WHEN** precursor m/z is recomputed from the labelled structure and adduct for enveda-np-examples rows
- **THEN** the median absolute error is below 10 ppm
