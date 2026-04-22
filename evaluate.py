import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# load the training dataset
data = pd.read_csv('data/real_estate.csv')
print(data.head())
print(data.dtypes)
print("\nMissing values:\n", data.isnull().sum())

numeric_features = ['house_age', 'transit_distance','local_convenience_stores','latitude','longitude']
categorical_features = ['transaction_date',]
label = data['price_per_unit']

fig, ax = plt.subplots(2, 1, figsize=(9,12))
ax[0].hist(label, bins=100)
ax[0].axvline(label.mean(), color='magenta', linestyle='dashed', linewidth=2)
ax[0].axvline(label.median(), color='cyan', linestyle='dashed', linewidth=2)
ax[0].set_ylabel('Frequency')
ax[1].boxplot(label, vert=False)
ax[1].set_xlabel('Price')
fig.suptitle('Price per Unity Distribution')
plt.show()


for col in numeric_features:
    fig = plt.figure(figsize=(9,6))
    ax = fig.gca()
    feature = data[col]
    feature.hist(bins=100, ax=ax)
    ax.axvline(feature.mean(), color='magenta',linestyle='dashed',linewidth=2)
    ax.axvline(feature.median(), color='cyan',linestyle='dashed',linewidth=2)
    ax.set_title(col)
    plt.show()


for col in categorical_features:
    counts = data[col].value_counts().sort_index()
    fig = plt.figure(figsize=(9,6))
    ax = fig.gca()
    counts.plot.bar(ax=ax, color='steelblue')
    ax.set_title(col + ' counts')
    plt.show()


for col in numeric_features:
    correlation = data[col].corr(label)
    plt.figure(figsize=(9,6))
    plt.scatter(data[col],label)
    plt.xlabel(col)
    plt.ylabel('Price Per Unit')
    plt.title(f'Price Per Unit vs {col} - correlation: {correlation:.2f}')
    plt.show()

