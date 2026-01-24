#-----------------------------------------------------------------------------#
# ---- NON-NATIVE MODULES
#-----------------------------------------------------------------------------#
import polars as pl

#-----------------------------------------------------------------------------#
# ---- DATASETS
#-----------------------------------------------------------------------------#
# Linear Regression (target = median_house_value)
df_housing = pl.read_csv('https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv')

# Binary Classification (target = Survived)
df_titanic = pl.read_csv('https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv')

# Multiclass Classification (target = species)
df_iris = pl.read_csv('hf://datasets/nameexhaustion/polars-docs/iris.csv')

#-----------------------------------------------------------------------------#
# ---- EXPORT
#-----------------------------------------------------------------------------#
df_housing.write_parquet('./datasets/housing.parquet')
df_titanic.write_parquet('./datasets/titanic.parquet')
df_iris.write_parquet('./datasets/iris.parquet')
