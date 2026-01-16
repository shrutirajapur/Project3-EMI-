import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("cleaned_data.csv")

# Regression CSV
regression_df = df.copy()
#regression_df.drop(columns=['School_Type'], inplace=True)
regression_df.to_csv("regression_data.csv", index=False)

# Classification CSV
classification_df = df.copy()
le = LabelEncoder()
#classification_df['School_Type'] = le.fit_transform(classification_df['School_Type'])
#classification_df['Result'] = le.fit_transform(classification_df['Result'])
classification_df.to_csv("classification_data.csv", index=False)

print("CSV files created successfully")
