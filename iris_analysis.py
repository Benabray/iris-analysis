import pandas as pd
from sklearn.datasets import load_iris
iris=load_iris()
df=pd.DataFrame(data=iris.data,columns=iris.feature_names)
df['species']=pd.Categorical.from_codes(iris.target,iris.target_names)
print('first 5 rows of the dataset')
print(df.head())
print('\n Data types:')
print(df.dtypes)
print('\n Missing values:')
print(df.isnull().sum())
print('\n basic statistics:')
print(df.describe())
print('\n Average measurements per species:')
grouped_means=df.groupby('species').mean()
print(grouped_means)
for species in grouped_means.index:
    print(f'\n{species.capitalize()} average measurements:')
    print(grouped_means.loc[species])

# Line chart section
import matplotlib.pyplot as pit
import seaborn as sns
sns.set(style="whitegrid")
pit.figure(figsize=(10,6))

for species in df['species'].unique():
    species_data=df[df['species']==species]
    pit.plot(
        species_data.index,
        species_data['petal length (cm)'],
        label=species,
        linewidth=2
    )
    pit.title("petal length trend by species",fontsize=14)
    pit.xlabel("sample index",fontsize=12)
    pit.ylabel('petal length (cm)',fontsize=12)
    pit.legend(title='species')
    pit.grid(True)
    pit.tight_layout()
    pit.show()
    
    
#Bar chart section
avg_petal_length=df.groupby('species')['petal length (cm)'].mean().reset_index()
pit.figure(figsize=(8,5))
sns.barplot(
    x='species',
    y='petal length (cm)',
    data=avg_petal_length,
    palette='pastel'
    
)
pit.title("Average petal length per species",fontsize=14)
pit.xlabel("Species",fontsize=12)
pit.ylabel("Petal length (cm)",fontsize=12)
pit.grid(axis='y')
pit.tight_layout()
pit.show()


#Histogram section
pit.figure(figsize=(8,5))
sns.histplot(
    df['sepal width (cm)'],
    bins=20,
    kde=True,
    color='skyblue'
)
pit.title("distribution of sepal width",fontsize=14)
pit.xlabel("sepal width (cm)",fontsize=12)
pit.ylabel('frequency',fontsize=12)
pit.grid(True)
pit.tight_layout()
pit.show()


#Scatter plot section
pit.figure(figsize=(8,5))
sns.scatterplot(
    x='sepal length (cm)',
    y='petal length (cm)',
    hue='species',
    data=df,
    palette='deep',
    s=70,
    edgecolor='black'
)
pit.title("sepal length vs petal length by species",fontsize=14)
pit.xlabel('sepal legnth (cm)',fontsize=12)
pit.ylabel("petal length (cm)",fontsize=12)
pit.legend(title='species')
pit.grid(True)
pit.tight_layout()
pit.show()