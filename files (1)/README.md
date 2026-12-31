# PLC -> PC parameter mapper (v2, final PC list = pc_parameter_all.xlsx)

## Files
- plc_pc_mapper.py     code (train / evaluate / predict). Keep next to the model file.
- mapper_model.joblib  trained model; contains a built-in copy of the final PC list (3,942 unique tags)
- pc_parameter_all.xlsx the final PC parameter list used for training
- oof_predictions.xlsx held-out predictions for every historical row
- example_plc_input.xlsx / example_mappings.xlsx  input format + sample output (in-sample demo)

## Use
    pip install lightgbm rapidfuzz scikit-learn scipy pandas openpyxl joblib
    python plc_pc_mapper.py predict --model mapper_model.joblib --plc my_plc_list.xlsx --out mappings.xlsx
    # optional: --pc newer_pc_list.xlsx  to use an updated list instead of the built-in one

PLC input columns: Data Type, Access, PLC Parameter. One project per run.
PC list columns: ID, Data type, Name, DisplayName, Category (or Device Name). Duplicate rows with the same Name+Category are merged;
the ID whose data type matches the PLC tag is returned, the others are shown in "Other IDs (same tag)".

## Retrain
    python plc_pc_mapper.py train --history historical_mappings.xlsx --pc pc_parameter_all.xlsx --out mapper_model.joblib

## Validation (leave-one-project-out)
| | old PC list | final PC list |
|---|---|---|
| History rows whose true PC tag is in the list | 64.7% | 90.2% |
| Correct, % of all rows with a known PC tag | 58.7% | 80.6% |
| Correct, % of rows where the tag is in the list | 90.8% | 89.3% |
| High-confidence precision / share of mapped rows | 93.2% / 60% | 91.8% / 85% |
Blind predict() test (projects held out of training): project 13 99.4%, project 11 44.1%.
