import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

dataset= pd.read_csv("Housing.csv")
x= dataset.iloc[:, :5].values
y= dataset.iloc[:, 5].values
print(x)
print(y)

#missing values 
missing_values= dataset.isna()
print('Missing values are:\n',missing_values,'\n')

missing_per_column= dataset.isna().sum()
print('No. of mssing values per column are:', missing_per_column,"\n")

total_missing= dataset.isna().sum().sum()
print('Total missing values are:', total_missing,"\n")

#imputer= SimpleImputer(missing_values=np.nan, strategy="mean")

#train test split
x_train, x_test, y_train, y_test= train_test_split(x, y, test_size=0.2, random_state=1)
print(x_train,"\n",y_train,"\n",x_test,"\n",y_test)



