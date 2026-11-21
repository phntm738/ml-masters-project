import ast
import json

import pandas as pd

TARGET_ORDER = ["NORM", "MI", "STTC", "CD", "HYP"]

ptbxl_database = pd.read_csv("ptbxl_database.csv", low_memory=False)
scp = pd.read_csv("scp_statements.csv", index_col=0)

ptbxl_database["scp_codes"] = ptbxl_database["scp_codes"].apply(ast.literal_eval)
diagnostic_scp = scp[scp["diagnostic"] == 1]
code_to_class = diagnostic_scp["diagnostic_class"].dropna().to_dict()


def get_classes(codes):
    classes = []

    for code in codes:
        if code in code_to_class:
            cls = code_to_class[code]

            if cls not in classes:
                classes.append(cls)

    return classes


def create_target(classes: list[str]) -> list[int]:
    target_dict = {superclass: 0 for superclass in TARGET_ORDER}
    for cls in classes:
        target_dict[cls] = 1
    return [target_dict[superclass] for superclass in TARGET_ORDER]


# mapping all diagnostic codes to superclasses
ptbxl_database["diagnostic_classes"] = ptbxl_database["scp_codes"].apply(get_classes)

# removing records without any diagnostic superclasses
ptbxl_database = ptbxl_database[
    ptbxl_database["diagnostic_classes"].apply(lambda x: len(x) > 0)
]

# creating target vectors
ptbxl_database["target"] = ptbxl_database["diagnostic_classes"].apply(create_target)

# separating samples
train_data = ptbxl_database.loc[ptbxl_database["strat_fold"].between(1, 8)].copy()
train_data = train_data.reset_index(drop=True)
val_data = ptbxl_database.loc[ptbxl_database["strat_fold"] == 9].copy()
val_data = val_data.reset_index(drop=True)
test_data = ptbxl_database.loc[ptbxl_database["strat_fold"] == 10].copy()
test_data = test_data.reset_index(drop=True)

# saving to files
columns = ["ecg_id", "diagnostic_classes", "target", "strat_fold"]
train_data["target"] = train_data["target"].apply(json.dumps)
train_data.to_csv("database_train.csv", columns=columns, index=False)
val_data["target"] = val_data["target"].apply(json.dumps)
val_data.to_csv("database_val.csv", columns=columns, index=False)
test_data["target"] = test_data["target"].apply(json.dumps)
test_data.to_csv("database_test.csv", columns=columns, index=False)
