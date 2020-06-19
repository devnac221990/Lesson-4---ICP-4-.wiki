**Program 1 **

Find the correlation between ‘survived’ (target column) and ‘sex’ column for the Titanic use case in class.
 Do you think we should keep this feature?

Program Description:
1) In this program, we have a given dataset consisting of various values, we need to perform a data analysis and find a correlation between survival data and sex data.
2) In the first step the data will be imported using the pandas library. 
3) In the next step we will import other libraries seaborn, matplotlib and random to analyze values and interpret the data to plot a graph.
4) Then the data from the file is import using the above libraries
5) after getting the top 5 rows of the dataset printed and getting the shape of the dataset 
6) In the final step, the data will be plotted by setting the x and y axis with the respective legends. The graph plotted will determine the correlation between the survival rate and sex of the person(male/female).

Source Code/ Program:
#importing different libraries to read the CSV file and load the data
import pandas as pd
import numpy as np
import random as rnd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import Perceptron
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score
#to load the data from the file
train_df = pd.read_csv('D:/data lesson 4 glass/Python_Lesson4/train.csv')
# Displays the first five rows of the dataset
train_df.head()
print(train_df.head())
train_df.isnull().sum()
print(train_df.isnull().sum())
import seaborn as sns
import matplotlib.pyplot as plt

# Plotting data to get the correlation
sns.catplot(x ="Sex", hue ="Survived", kind ="count", data = train_df)
print(sns.catplot(x ="Sex", hue ="Survived", kind ="count", data = train_df))

Output: 
"C:\Users\Devna Chaturvedi\PycharmProjects\untitled1\venv\Scripts\python.exe" "C:\Program Files\JetBrains\PyCharm Community Edition 2020.1.2\plugins\python-ce\helpers\pydev\pydevconsole.py" --mode=client --port=57972
import sys; print('Python %s on %s' % (sys.version, sys.platform))
sys.path.extend(['C:\\Users\\Devna Chaturvedi\\PycharmProjects\\untitled1', 'C:/Users/Devna Chaturvedi/PycharmProjects/untitled1'])
PyDev console: starting.
Python 3.7.6 (default, Jan  8 2020, 20:23:39) [MSC v.1916 64 bit (AMD64)] on win32
>>> runfile('C:/Users/Devna Chaturvedi/PycharmProjects/untitled1/ICP 4.py', wdir='C:/Users/Devna Chaturvedi/PycharmProjects/untitled1')
Backend TkAgg is interactive backend. Turning interactive mode on.
   PassengerId  Survived  Pclass  ...     Fare Cabin  Embarked
0            1         0       3  ...   7.2500   NaN         S
1            2         1       1  ...  71.2833   C85         C
2            3         1       3  ...   7.9250   NaN         S
3            4         1       1  ...  53.1000  C123         S
4            5         0       3  ...   8.0500   NaN         S
[5 rows x 12 columns]
PassengerId      0
Survived         0
Pclass           0
Name             0
Sex              0
Age            177
SibSp            0
Parch            0
Ticket           0
Fare             0
Cabin          687
Embarked         2
dtype: int64
<seaborn.axisgrid.FacetGrid object at 0x0000022210A00388>

Image :

The image of the correlation plot has been attached in the documents file.

Program 2

Implement the Naïve Bayes method using scikit-learn library
Use dataset available in https://umkc.box.com/s/ea6wn1cidukan67t02j60nmp1ljln3kd 
Use train_test_split to create training and testing part
Evaluate the model on testing part using score and 
classification_report(y_true, y_pred)

Program Description

1. In the following program a given dataset glass,csv has been provided.
2. By using this dataset we need to implement the Naive Bayes classifier method and determine the accuracy of the program. 
3. First we will import the libraries panda, sklearn metrics, bumpy, random, matplotlib and others.
4. After loading the file, the data will be seen through to do the required analysis. 
5. Tha parameters consisting of size of the data, information related to data will be checked.
6. The Naive bayes object will be created, followed by creating x and y variables.
7. After creating the variables the training model and test model will be created using train_test_split.
8. After running the prediction for the model the accuracy score will be given in the output.
9. The accuracy obtained by this method is 0.48, this accuracy value will be compared with the accuracy value obtained from SVM method.

Source Code/ program:

import pandas as pd

df = pd.read_csv("D:\data lesson 4 glass\Python_Lesson4\glass.csv")
print(df)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

#this will help in displaying the top 5 values from the dataset
df.head()
print(df.head())


df.shape
df.info()
df.describe()

print(df.describe)

df.isnull().sum()

nb = GaussianNB() # Create a Naive Bayes object

x = df.drop(columns=['Type'])# variables x and y are created
y = df['Type']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=4) #to create train and test data

nb.fit(x_train, y_train)#training part of the model
#Predict testing set
y_pred = nb.predict(x_test)

print(accuracy_score(y_test, y_pred)) #performing the accuracy check for the model

Output:
"C:\Users\Devna Chaturvedi\PycharmProjects\untitled1\venv\Scripts\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled1/ICP 4 - program 2.py"
          RI     Na    Mg    Al     Si     K    Ca    Ba   Fe  Type
0    1.52101  13.64  4.49  1.10  71.78  0.06  8.75  0.00  0.0     1
1    1.51761  13.89  3.60  1.36  72.73  0.48  7.83  0.00  0.0     1
2    1.51618  13.53  3.55  1.54  72.99  0.39  7.78  0.00  0.0     1
3    1.51766  13.21  3.69  1.29  72.61  0.57  8.22  0.00  0.0     1
4    1.51742  13.27  3.62  1.24  73.08  0.55  8.07  0.00  0.0     1
..       ...    ...   ...   ...    ...   ...   ...   ...  ...   ...
209  1.51623  14.14  0.00  2.88  72.61  0.08  9.18  1.06  0.0     7
210  1.51685  14.92  0.00  1.99  73.06  0.00  8.40  1.59  0.0     7
211  1.52065  14.36  0.00  2.02  73.42  0.00  8.44  1.64  0.0     7
212  1.51651  14.38  0.00  1.94  73.61  0.00  8.48  1.57  0.0     7
213  1.51711  14.23  0.00  2.08  73.36  0.00  8.62  1.67  0.0     7

[214 rows x 10 columns]
        RI     Na    Mg    Al     Si     K    Ca   Ba   Fe  Type
0  1.52101  13.64  4.49  1.10  71.78  0.06  8.75  0.0  0.0     1
1  1.51761  13.89  3.60  1.36  72.73  0.48  7.83  0.0  0.0     1
2  1.51618  13.53  3.55  1.54  72.99  0.39  7.78  0.0  0.0     1
3  1.51766  13.21  3.69  1.29  72.61  0.57  8.22  0.0  0.0     1
4  1.51742  13.27  3.62  1.24  73.08  0.55  8.07  0.0  0.0     1
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 214 entries, 0 to 213
Data columns (total 10 columns):
 #   Column  Non-Null Count  Dtype  
---  ------  --------------  -----  
 0   RI      214 non-null    float64
 1   Na      214 non-null    float64
 2   Mg      214 non-null    float64
 3   Al      214 non-null    float64
 4   Si      214 non-null    float64
 5   K       214 non-null    float64
 6   Ca      214 non-null    float64
 7   Ba      214 non-null    float64
 8   Fe      214 non-null    float64
 9   Type    214 non-null    int64  
dtypes: float64(9), int64(1)
memory usage: 16.8 KB
<bound method NDFrame.describe of           RI     Na    Mg    Al     Si     K    Ca    Ba   Fe  Type
0    1.52101  13.64  4.49  1.10  71.78  0.06  8.75  0.00  0.0     1
1    1.51761  13.89  3.60  1.36  72.73  0.48  7.83  0.00  0.0     1
2    1.51618  13.53  3.55  1.54  72.99  0.39  7.78  0.00  0.0     1
3    1.51766  13.21  3.69  1.29  72.61  0.57  8.22  0.00  0.0     1
4    1.51742  13.27  3.62  1.24  73.08  0.55  8.07  0.00  0.0     1
..       ...    ...   ...   ...    ...   ...   ...   ...  ...   ...
209  1.51623  14.14  0.00  2.88  72.61  0.08  9.18  1.06  0.0     7
210  1.51685  14.92  0.00  1.99  73.06  0.00  8.40  1.59  0.0     7
211  1.52065  14.36  0.00  2.02  73.42  0.00  8.44  1.64  0.0     7
212  1.51651  14.38  0.00  1.94  73.61  0.00  8.48  1.57  0.0     7
213  1.51711  14.23  0.00  2.08  73.36  0.00  8.62  1.67  0.0     7

[214 rows x 10 columns]>
0.4883720930232558

Process finished with exit code 0

Program 3:

Implement linear SVM method using scikit library
Use the same dataset above
Use train_test_split to create training and testing part
Evaluate the model on testing part using score and 
classification_report(y_true, y_pred)
Which algorithm you got better accuracy? Can you justify why?

Program Description:
1. The same dataset as used above glass.csv is used to perform data analysis using SVM method.
2. The various libraries are imported to load the files and go through the data set to perform analysis.
3. Iris is used to import data from the dataset. 
4. Afetr loading the dataset the variables x and y are created.
5. This is followed by creating the testing and training part.
6. The linear SVM classifier is imported to train the model with the data and give predictions for the dataset.
7. The model accuracy is checked with svm predictions.
8. the accuracy score obtained is 0.97
**Answer: **
The SVM method gives a higher accuracy compared to naive Bayes classifier method
the difference in the accuracy is because the in the naive bayes method the features are treated independently whereas in the SVM method the interactions between the features are looked upon up to a certain extent and laos it is using a non-linear kernel.As a result SVM is more accurate in capturing the interactions and giving a more accurate score

**Source Code:**

import pandas as pd
from sklearn.svm._libsvm import predict

iris = pd.read_csv("D:/data lesson 4 glass/Python_Lesson4/glass.csv")
print(iris)
#to import varios libraries

from sklearn import datasets, metrics
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split



iris = datasets.load_iris()

# to provide labels for x and y axis x - features and y will be labels
X = iris.data
y = iris.target

# splitting  X and Y into train and test data
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 0)

# training a linear SVM classifier
from sklearn.svm import SVC
svm_model_linear = SVC(kernel = 'linear', C = 1).fit(X_train, y_train)
svm_predictions = svm_model_linear.predict(X_test)

# model accuracy for X_test
accuracy = svm_model_linear.score(X_test, y_test)

# the confusion matrix is created for predictions on SVM
cm = confusion_matrix(y_test, svm_predictions)

print(accuracy)


Output:

"C:\Users\Devna Chaturvedi\PycharmProjects\untitled1\venv\Scripts\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled1/ICP 4 - Program 3.py"
          RI     Na    Mg    Al     Si     K    Ca    Ba   Fe  Type
0    1.52101  13.64  4.49  1.10  71.78  0.06  8.75  0.00  0.0     1
1    1.51761  13.89  3.60  1.36  72.73  0.48  7.83  0.00  0.0     1
2    1.51618  13.53  3.55  1.54  72.99  0.39  7.78  0.00  0.0     1
3    1.51766  13.21  3.69  1.29  72.61  0.57  8.22  0.00  0.0     1
4    1.51742  13.27  3.62  1.24  73.08  0.55  8.07  0.00  0.0     1
..       ...    ...   ...   ...    ...   ...   ...   ...  ...   ...
209  1.51623  14.14  0.00  2.88  72.61  0.08  9.18  1.06  0.0     7
210  1.51685  14.92  0.00  1.99  73.06  0.00  8.40  1.59  0.0     7
211  1.52065  14.36  0.00  2.02  73.42  0.00  8.44  1.64  0.0     7
212  1.51651  14.38  0.00  1.94  73.61  0.00  8.48  1.57  0.0     7
213  1.51711  14.23  0.00  2.08  73.36  0.00  8.62  1.67  0.0     7

[214 rows x 10 columns]
0.9736842105263158

Process finished with exit code 0