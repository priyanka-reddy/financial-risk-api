# Archived notebook

`01_data_build_and_target_creation_original.ipynb` is the original exploratory notebook this project started from. It is kept for reference only:

- **It is not run** by the data generator, the training pipeline, the API or the tests, and editing it changes nothing.
- **It does not match current behaviour:**
  - it reads the three source CSVs from its own working directory, while the project now generates them with `python generate_data.py`;
  - it always uses XGBoost as the final model, while the pipeline now trains the model with the best cross-validated score;
  - it relies on global random seeds and writes its outputs next to the notebook.
- The feature engineering and synthetic-target logic it contains were moved into `src/feature_engineering.py` and `src/target_creation.py` without changing results.

All current logic lives in `src/`. Use `python generate_data.py` and `python run_pipeline.py` to create the data and train the model, `python -m uvicorn main:app` to serve the API, and `../02_modular_project_walkthrough.ipynb` to explore the pipeline step by step.
