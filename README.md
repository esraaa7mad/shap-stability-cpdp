# Datasets

The raw datasets are **not redistributed** in this repository. Obtain them from their original public sources and place the CSV files in three folders (or upload them when a notebook asks for them in Colab).

| Family | Projects | Expected file names | Source |
|---|---|---|---|
| NASA / PROMISE | CM1, JM1, KC1, KC2, PC1 | `cm1.csv`, `jm1.csv`, `kc1.csv`, `kc2.csv`, `pc1.csv` | PROMISE repository of empirical software engineering data (Boetticher, Menzies & Ostrand, 2007) |
| AEEEM | Equinox (EQ), Eclipse JDT (JDT), Lucene (LC), Mylyn (ML), Eclipse PDE (PDE) | any name containing `eq`/`equinox`, `jdt`, `lc`/`lucene`, `ml`/`mylyn`, `pde` | Bug prediction dataset, D'Ambros, Lanza & Robbes (2012) |
| ReLink | Apache, Safe, ZXing | any name containing `apache`, `safe`, `zxing` | Wu, Zhang, Kim & Cheung, ReLink (2011) |

<!-- TODO: add the exact download URL you used for each family -->

## Notes
- **Labels.** NASA: `defects` (KC2: `problems`, yes/no). AEEEM: `bugs` (defective if > 0). ReLink: `isDefective`. The notebooks detect the label column automatically and binarize it.
- **Leakage control.** Post-release bug-count columns other than the label (e.g., `nonTrivialBugs`, `majorBugs`, `criticalBugs`, `highPriorityBugs`) and identifier columns (e.g., `classname`) are removed.
- **Common features.** NASA: 21 static code metrics; AEEEM: 15 change (process) metrics; ReLink: 26 code metrics. The notebooks stop with an error if a different number of common features is found.
- **JM1 sampling.** JM1 is reduced once to 2,000 modules with `random_state = 42` before any modelling; the same sample is used for every classifier and seed.
