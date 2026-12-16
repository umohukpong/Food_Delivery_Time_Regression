"""Group A068 — 
"""

# 1. Setup and reproducible paths
# sys provides the Python version, imported-module registry and command-line arguments.
import sys
# Path handles files and folders without manually assembling Windows/Linux path separators.
from pathlib import Path
# datetime creates a unique timestamp for a fresh study-run output folder.
from datetime import datetime
# perf_counter measures elapsed seconds for progress and runtime reporting.
from time import perf_counter
# NumPy (np) handles numerical arrays, absolute values and vectorised calculations.
import numpy as np
# pandas (pd) reads CSVs and provides tables called DataFrames and columns called Series.
import pandas as pd
# pyplot (plt) creates, saves and displays charts using Matplotlib.
import matplotlib.pyplot as plt
# notebook_display renders rich tables and figures inside a Jupyter notebook.
from IPython.display import display as notebook_display
# clone copies a scikit-learn estimator’s settings without carrying fitted data or learned coefficients.
from sklearn.base import clone
# train_test_split separates data; KFold defines folds; GridSearchCV compares settings;
# learning_curve compares training sample sizes; cross_val_score evaluates a fixed configuration across folds.
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, learning_curve, cross_val_score
# ColumnTransformer applies different preprocessing to specified column groups.
from sklearn.compose import ColumnTransformer
# Pipeline chains preprocessing, feature selection and model fitting in the correct order.
from sklearn.pipeline import Pipeline
# SimpleImputer estimates missing values using a chosen rule such as median or mode.
from sklearn.impute import SimpleImputer
# StandardScaler centres/scales numbers; OneHotEncoder converts categories to binary indicator columns.
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# SelectKBest retains a chosen number of features; f_regression gives an individual linear-association F score.
from sklearn.feature_selection import SelectKBest, f_regression
# LinearRegression fits a weighted sum of features using least squares.
from sklearn.linear_model import LinearRegression
# DecisionTreeRegressor splits observations into groups and predicts a numerical value at each leaf.
from sklearn.tree import DecisionTreeRegressor
# RandomForestRegressor averages predictions from many decision trees.
from sklearn.ensemble import RandomForestRegressor
# DummyRegressor gives a simple reference prediction, here the training-target mean.
from sklearn.dummy import DummyRegressor
# MAE is average absolute error; MSE is average squared error; R² compares squared error with a mean reference.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# threadpool_limits restricts native numerical-library threads to reduce CPU load.
from threadpoolctl import threadpool_limits

# ipykernel is loaded in Jupyter; sys.modules records imported modules.
IN_NOTEBOOK = 'ipykernel' in sys.modules
# Outside Jupyter, show desktop windows unless the command includes --no-show.
SHOW_PLOTS = not IN_NOTEBOOK and '--no-show' not in sys.argv
# Agg is a non-interactive renderer for saving PNG files; switch before creating any figures.
if not IN_NOTEBOOK and not SHOW_PLOTS:
    plt.switch_backend('Agg')
# TkAgg and QtAgg are graphical backends using the Tk and Qt GUI toolkits with the Agg renderer.
# Try them only if desktop windows were requested and the existing backend is save-only.
if SHOW_PLOTS and plt.get_backend().lower() == 'agg':
    # A tuple is an ordered, fixed collection; try Tk first, then Qt.
    for backend in ('TkAgg', 'QtAgg'):
        # Try to activate the backend; missing GUI libraries or a headless session may prevent it.
        try:
            plt.switch_backend(backend)
            # Stop trying after the first successful backend switch.
            break
        except (ImportError, RuntimeError):
            # Continue to the next backend when this one is unavailable.
            continue
    else:
        # The for-loop else runs only when no break occurred; files can still be saved.
        SHOW_PLOTS = False
        print('No desktop graphical backend available; charts will still be saved.')

# In Jupyter, use rich display. In a normal terminal, print readable table text instead.
if IN_NOTEBOOK:
    display = notebook_display
else:
    # This function accepts a table or another object and prints it in a terminal-friendly way.
    def display(value):
        # hasattr checks for a method named to_string before using it.
        print(value.to_string() if hasattr(value, 'to_string') else value)

# Start the elapsed-time clock.
start = perf_counter()
# In a notebook, start in the working folder; in a script, start in the script’s parent folder.
current = Path.cwd() if IN_NOTEBOOK else Path(__file__).resolve().parent
# Locate the project by looking for the dataset in the current folder and its parent folders.
ROOT = None
# [current, *current.parents] builds a list including every parent directory.
for folder in [current, *current.parents]:
    # is_file() is True only if the expected CSV exists at this location.
    if (folder / 'data' / 'Food_Delivery_Times.csv').is_file():
        ROOT = folder
        break
# Fail clearly if the project folder cannot be found, rather than reading the wrong file.
if ROOT is None:
    raise FileNotFoundError('Open the extracted study folder with data/, notebooks/ and src/ together.')

# Create a fresh timestamped folder for this demonstration; no existing files are deleted.
# %Y%m%d = year/month/day, %H%M%S = hour/minute/second, %f = microseconds.
run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
# The new directory is separate from the original assessment output folder.
OUT = ROOT / 'study_runs' / f'run_{run_id}'
# Put figures in a subdirectory of this run.
FIG = OUT / 'figures'
# parents=True makes missing parent folders; exist_ok=False refuses to reuse an existing run folder.
FIG.mkdir(parents=True, exist_ok=False)
# rcParams controls the default appearance of all charts in this run.
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.titleweight': 'bold'})
# Three reusable hexadecimal colour codes keep chart styling consistent.
BLUE, TEAL, AMBER = '#155EAC', '#008C95', '#E69A32'

# Define a reusable helper: fig is the whole chart, filename is its output name.
def finish(fig, filename):
    # Adjust spacing so axis labels and titles are less likely to overlap.
    fig.tight_layout()
    # Save the PNG with 145 dots per inch; tight bounding box reduces unnecessary margins.
    fig.savefig(FIG / filename, dpi=145, bbox_inches='tight')
    # In Jupyter, show the chart immediately inside its cell.
    if IN_NOTEBOOK:
        display(fig)
        # Close its figure object after display to prevent duplicate output and reduce memory use.
        plt.close(fig)
    # In save-only mode, close each chart after saving it.
    elif not SHOW_PLOTS:
        plt.close(fig)
# Print the Python version, project location and fresh output path for reproducibility.
print('Python:', sys.version.split()[0], '| Project:', ROOT)
print('Fresh study output folder:', OUT)

# 2. Load and inspect the dataset
# Read the CSV into a table (a pandas DataFrame). Each row represents one order.
# pd.read_csv loads the comma-separated file into df, a DataFrame (a table with named columns). ROOT is the project folder; / joins path components.
df = pd.read_csv(ROOT / 'data' / 'Food_Delivery_Times.csv')
# Store the name of the numerical outcome in a variable so it can be reused throughout the analysis.
target = 'Delivery_Time_min'
# A list in square brackets stores the three original numerical predictor column names.
num = ['Distance_km', 'Preparation_Time_min', 'Courier_Experience_yrs']
# This list stores four categorical predictors; their values are words or groups rather than measured quantities.
cat = ['Weather', 'Traffic_Level', 'Time_of_Day', 'Vehicle_Type']
# shape returns (number of rows, number of columns).
print('Shape:', df.shape)
# head() returns the first five rows by default; display shows the table.
display(df.head())
# info() reports each column, its non-null count and data type.
df.info()
# duplicated() returns True for repeated rows; sum counts True values. nunique() counts distinct order IDs.
print('Duplicate rows:', df.duplicated().sum(), '| Unique IDs:', df.Order_ID.nunique())
# Combine numerical columns and target, then describe() gives count, mean, SD, quartiles and range; round(2) is for display only.
display(df[num + [target]].describe().round(2))
# isna() marks absent targets, and sum() counts them; missing outcomes cannot be used as supervised labels.
print('Missing target:', df[target].isna().sum())

# 3. Missing values: audit and method comparison
# Count blank cells in each column before making any changes.
# Create a DataFrame with one row per column: sum counts missing cells and mean times 100 gives their percentage.
missing = pd.DataFrame({'Missing': df.isna().sum(), 'Percent': df.isna().mean()*100})
# Display the missing-value audit before cleaning.
display(missing)
# any(axis=1) tests across each row; sum counts orders with at least one blank.
print('Rows with any missing field:', df.isna().any(axis=1).sum())
# dropna() here is a comparison only; len counts how many entirely complete orders would remain.
print('Complete-case rows (comparison only):', len(df.dropna()))
# subplots creates a Figure (whole canvas) and an Axes (plot area); figsize is width and height in inches.
fig, ax = plt.subplots(figsize=(8,4))
# Filter the audit to columns where the missing count is greater than zero.
m = missing[missing.Missing > 0]
# barh draws horizontal bars; index gives category names and Missing gives the bar lengths.
ax.barh(m.index, m.Missing, color=TEAL)
# Label the horizontal axis and give the chart a descriptive title.
ax.set(xlabel='Missing observations', title='Missing data by variable')
# Call finish() to save the chart as a PNG and display it in the notebook.
finish(fig, '01_missing_values.png')
# Drop only absent outcomes / exact duplicates if present; preserve incomplete predictors.
# Remove exact duplicate rows and rows missing the target only; copy() makes a separate table. Predictor gaps are retained.
clean = df.drop_duplicates().dropna(subset=[target]).copy()
# Print the number of usable labelled rows remaining after these checks.
print('Usable rows after target/duplicate check:', len(clean))

# 4. EDA: distributions and relationships
# A histogram counts orders in delivery-time intervals.
# Create a canvas for the distribution plot.
fig, ax = plt.subplots(figsize=(8,4.3))
# hist groups delivery durations into 20 intervals (bins); each bar counts observations in an interval.
ax.hist(clean[target], bins=20, color=BLUE, edgecolor='white')
# axvline adds an amber vertical reference line at the median (middle delivery duration).
ax.axvline(clean[target].median(), color=AMBER, linewidth=2, label='Median')
# Name the x-axis in minutes and y-axis in orders; legend() identifies the median line.
ax.set(xlabel='Delivery time (min)', ylabel='Orders', title='Distribution of delivery time'); ax.legend()
# Save/display the histogram.
finish(fig, '02_histogram.png')
# Use quartiles to flag unusual delivery times; flags do not mean errors.
# quantile([.25,.75]) gives Q1 and Q3; the IQR is Q3 minus Q1.
q1, q3 = clean[target].quantile([.25,.75]); iqr=q3-q1
# Count values outside Q1 − 1.5×IQR or Q3 + 1.5×IQR; | means logical OR for the Boolean arrays.
flagged = ((clean[target] < q1-1.5*iqr) | (clean[target] > q3+1.5*iqr)).sum()
# Prepare a wide, shallow canvas for a horizontal box plot.
fig, ax = plt.subplots(figsize=(8,3.1))
# boxplot shows the quartiles, median, whiskers and potential outliers; vert=False makes it horizontal.
ax.boxplot(clean[target], vert=False, patch_artist=True, boxprops={'facecolor': '#BBDFF4'})
# Label the time axis; remove unused y-axis tick marks because there is only one distribution.
ax.set(xlabel='Delivery time (min)', title='Delivery time: box plot and potential outliers'); ax.set_yticks([])
# Save/display the box plot.
finish(fig, '03_boxplot.png')
# Print both IQR thresholds and the number of flagged observations; a flag is not proof of an error.
print('IQR fences:', round(q1-1.5*iqr,2), round(q3+1.5*iqr,2), '| Flagged:', flagged)
# Each dot is one order; look for a relationship, not proof of cause.
# Create a new canvas for the distance scatter plot.
fig, ax = plt.subplots(figsize=(8,4.3))
# Each dot plots distance against delivery duration; alpha controls transparency and s is marker size.
ax.scatter(clean.Distance_km, clean[target], alpha=.45, s=17, color=BLUE)
# Label the axes with kilometres and minutes, respectively.
ax.set(xlabel='Distance (km)', ylabel='Delivery time (min)', title='Distance and delivery time')
# Save/display the scatter plot.
finish(fig, '04_distance_scatter.png')
# corr() calculates Pearson linear correlation, from −1 to +1; round to three decimal places.
print('Distance–time Pearson correlation:', round(clean.Distance_km.corr(clean[target]),3))
# Create a new canvas for the traffic comparison.
fig, ax = plt.subplots(figsize=(8,4.3))
# Group rows by observed traffic category, compute mean duration and count, order Low/Medium/High, and omit unavailable groups.
traffic = clean.groupby('Traffic_Level')[target].agg(['mean','count']).reindex(['Low','Medium','High']).dropna()
# bar draws vertical category bars; their heights are the means, and the colour list is sliced to the number of groups.
ax.bar(traffic.index, traffic['mean'], color=[TEAL, BLUE, AMBER][:len(traffic)])
# Label the vertical axis in minutes and describe the comparison.
ax.set(ylabel='Mean delivery time (min)', title='Average delivery time by traffic level')
# Save/display the traffic bar chart.
finish(fig, '05_traffic_bar.png')
# Show category means and sample counts rounded for readability.
display(traffic.round(2))
# Calculate pairwise Pearson correlations for the three original numerical inputs and target.
corr = clean[num+[target]].corr()
# Create a square-ish canvas for a heatmap.
fig, ax = plt.subplots(figsize=(7,5.4))
# imshow turns the matrix into colours; RdBu_r runs from blue (negative) to red (positive); fix the scale at −1 to +1.
im=ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
# Use short, readable names for the four matrix variables.
labels=['Distance','Preparation','Experience','Delivery time']
# Set matching row/column labels; rotate x labels to reduce overlap.
ax.set_xticks(range(4), labels, rotation=25, ha='right'); ax.set_yticks(range(4), labels)
# Loop over the four row indices (0 to 3).
for i in range(4):
    # Loop over the four columns and write the corresponding correlation in each cell; choose contrasting text colour.
    for j in range(4): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.65 else 'black')
# Add a colour scale and title; shrink controls the scale bar length.
fig.colorbar(im,ax=ax,shrink=.8); ax.set_title('Numerical feature correlations')
# Save/display the heatmap.
finish(fig, '06_correlation_heatmap.png')

# 5. Feature engineering, split and imputation audit
# X contains clues; y contains the answer. The ID is not a useful clue.
# X contains input features only; remove Order_ID (an identifier) and the target to avoid giving the answer to the model.
X = clean.drop(columns=['Order_ID',target]).copy()
# Add distance squared so the model can represent a curved relationship.
# ** means exponentiation: distance × distance gives a polynomial feature, not a second physical journey.
X['Distance_squared'] = X['Distance_km'] ** 2
# Append the engineered column to the numerical feature names; + joins these lists.
num_features = num + ['Distance_squared']
# y is the target Series, the known delivery time for each row.
y = clean[target]
# Put 20% aside as a final exam. Never learn settings from that exam.
# Split corresponding X and y rows together; test_size=.2 reserves 20%; random_state=42 makes this random split repeatable.
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42)
# Print the dimensions of training and test inputs, including the eight raw input columns.
print('Train:', X_train.shape, '| Test:', X_test.shape)
# Calculate replacement values from training rows only; the audit is for explanation.
# fit learns a median for each numerical column from training rows only; this object is for the audit.
num_imputer = SimpleImputer(strategy='median').fit(X_train[num_features])
# most_frequent learns a mode for each categorical column from training rows only.
cat_imputer = SimpleImputer(strategy='most_frequent').fit(X_train[cat])
# Create the audit table: names, method, fitted replacement and train/test missing counts. * repeats labels; list converts arrays.
replacements = pd.DataFrame({'Feature': num_features + cat, 'Method': ['Median']*len(num_features)+['Mode']*len(cat), 'Training replacement': list(num_imputer.statistics_)+list(cat_imputer.statistics_), 'Train missing': X_train[num_features+cat].isna().sum().values, 'Test missing': X_test[num_features+cat].isna().sum().values})
# Show the replacement values and how many blanks occur in each partition.
display(replacements)
# Write the audit as CSV; index=False avoids an extra row-index column.
replacements.to_csv(OUT/'imputation_audit.csv',index=False)
# transform fills missing values using fitted statistics; count remaining blanks across both transformed blocks.
print('Remaining missing cells after imputation (train):', pd.isna(num_imputer.transform(X_train[num_features])).sum()+pd.isna(cat_imputer.transform(X_train[cat])).sum())
# Build the real recipe: fill blanks, scale numbers, and turn categories into indicator columns.
# GridSearchCV refits this recipe inside each fold, so validation data cannot leak into training.
# ColumnTransformer applies separate preprocessing workflows to numerical and categorical columns.
preprocess = ColumnTransformer([
 # The numerical pipeline first fills missing values with medians, then standardises them (subtract mean, divide by SD).
 ('num', Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num_features),
 # The categorical pipeline fills blanks with modes and one-hot encodes categories. Unknown categories are ignored; sparse_output=False returns a dense array.
 ('cat', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])

# 6. Model development and fast five-fold tuning
# Split the 800 practice orders into five groups; each group takes a turn as validation.
# KFold divides training data into five folds; shuffle randomises assignments and the fixed seed makes them reproducible.
cv = KFold(n_splits=5,shuffle=True,random_state=42)
# A dictionary maps each model name to its estimator and a small grid of hyperparameters to compare.
specs = {
 # Linear regression fits a weighted sum of inputs; compare fitting an intercept versus forcing the transformed model through zero.
 'Linear Regression': (LinearRegression(), {'model__fit_intercept':[True,False]}),
 # Decision tree recursively splits data; compare depth 4 and 8 while requiring at least three rows per leaf.
 'Decision Tree': (DecisionTreeRegressor(random_state=42), {'model__max_depth':[4,8], 'model__min_samples_leaf':[3]}),
 # Random forest averages 60 trees; compare depth 6 versus no explicit maximum. n_jobs=1 uses one worker.
 'Random Forest': (RandomForestRegressor(n_estimators=60,random_state=42,n_jobs=1), {'model__max_depth':[6, None], 'model__min_samples_leaf':[3]})}
# Initialise containers for metric rows (list), fitted estimators (dictionary) and predictions (dictionary).
rows=[]; estimators={}; predictions={}
# Limit native numeric-library threads to one to reduce CPU contention; it does not change the mathematical algorithm.
with threadpool_limits(limits=1):
    # items() returns (name, value); unpack each value into its model and grid.
    for name,(model,grid) in specs.items():
        # Record this model’s start time using a high-resolution elapsed-time counter.
        t=perf_counter()
        # Print progress immediately; flush=True avoids waiting for a buffered console update.
        print('Training:',name,flush=True)
        # Keep the 12 strongest encoded features inside each fitted pipeline.
        # Create a fresh pipeline: clone copies settings without learned state; select scores features using f_regression and keeps 12; model fits the regression.
        pipe=Pipeline([('preprocess',clone(preprocess)),('select',SelectKBest(f_regression,k=12)),('model',model)])
        # Try the same compact settings as before; one worker avoids overloading the laptop.
        # GridSearchCV tests every listed combination over five folds. Negative RMSE is maximised; refit trains the chosen configuration on all 800 training rows.
        search=GridSearchCV(pipe,grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,refit=True,error_score='raise')
        # Fit every candidate pipeline using training folds only; preprocessing and feature selection are refitted within each fold.
        search.fit(X_train,y_train)
        # Save the best refitted pipeline under this model name.
        estimators[name]=search.best_estimator_
        # Predict held-out inputs and store the predicted delivery times; these are not used to select grid settings.
        pred=search.predict(X_test); predictions[name]=pred
        # CV spread is the population SD of the five validation RMSE values, not a confidence interval.
        # Record validation error, fold SD, held-out MAE/RMSE/R² and selected settings; **.5 is the square root of MSE.
        rows.append({'Model':name,'CV_RMSE':-search.best_score_,'CV_RMSE_SD':search.cv_results_['std_test_score'][search.best_index_],'Test_MAE':mean_absolute_error(y_test,pred),'Test_RMSE':mean_squared_error(y_test,pred)**.5,'Test_R2':r2_score(y_test,pred),'Best_parameters':str(search.best_params_)})
        # An f-string inserts the model name and elapsed seconds; .2f formats two decimal places.
        print(f'Finished {name} in {perf_counter()-t:.2f} s',flush=True)
# Build a results table, sort ascending by cross-validation RMSE and reset its row numbering.
results=pd.DataFrame(rows).sort_values('CV_RMSE').reset_index(drop=True)
# loc[0, "Model"] reads the name of the lowest-CV-error configuration in the sorted table.
best=results.loc[0,'Model']
# Display the model chosen using cross-validation (not its test score).
print('CV-selected model:', best)
# Display numeric columns to four decimals without changing their stored precision.
display(results.round(4))

# 7. Baseline, model evaluation and diagnostic plots
# A simple baseline always guesses the mean training delivery time.
# Fit a DummyRegressor that always predicts the mean of the training outcomes; it is a simple reference, not a fourth substantive algorithm.
baseline=DummyRegressor(strategy='mean').fit(X_train,y_train)
# Generate 200 constant baseline predictions on the same held-out input rows.
bp=baseline.predict(X_test)
# Calculate the baseline metrics using the same definitions as the other models.
baseline_row=pd.DataFrame([{'Model':'Mean baseline','Test_MAE':mean_absolute_error(y_test,bp),'Test_RMSE':mean_squared_error(y_test,bp)**.5,'Test_R2':r2_score(y_test,bp)}])
# Display the baseline table for comparison.
display(baseline_row.round(4))
# Save the model comparison table with full numeric precision.
results.to_csv(OUT/'model_metrics.csv',index=False)
# Save the baseline results separately.
baseline_row.to_csv(OUT/'baseline_metrics.csv',index=False)
# Create a canvas for comparing error values.
fig,ax=plt.subplots(figsize=(8,4.3))
# Concatenate model and baseline names/RMSE columns into one table; ignore_index creates a new row numbering.
compare=pd.concat([results[['Model','Test_RMSE']],baseline_row[['Model','Test_RMSE']]],ignore_index=True)
# Draw horizontal bars and reverse the y-axis so the first row is at the top.
ax.barh(compare.Model,compare.Test_RMSE,color=[TEAL,BLUE,BLUE,AMBER]); ax.invert_yaxis()
# enumerate supplies the bar index and value; place a two-decimal label just beyond each bar.
for i,v in enumerate(compare.Test_RMSE): ax.text(v+.15,i,f'{v:.2f}',va='center')
# Label error units and provide extra horizontal space so the bar labels fit.
ax.set(xlabel='Test RMSE (min) — lower is better',title='Regression models versus mean baseline'); ax.set_xlim(0,compare.Test_RMSE.max()*1.2)
# Save/display the model comparison chart.
finish(fig,'07_model_comparison.png')
# Compare answers with guesses and examine actual minus predicted errors.
# Retrieve predictions for the CV-selected model. Residual = observed minus predicted; positive means underprediction.
pred=predictions[best]; residual=y_test.to_numpy()-pred
# Create a canvas for comparing observed and predicted values.
fig,ax=plt.subplots(figsize=(7,5))
# Plot actual times on x and predicted times on y, one dot per test row.
ax.scatter(y_test,pred,alpha=.6,s=22,color=TEAL)
# Find the smallest and largest values across observations and predictions for the reference line.
lo=min(y_test.min(),pred.min()); hi=max(y_test.max(),pred.max())
# Draw the diagonal y=x: a point on this dashed line would be a perfect prediction.
ax.plot([lo,hi],[lo,hi],'--',color=AMBER,label='Perfect prediction')
# Label both axes in minutes and identify the chosen model and reference line.
ax.set(xlabel='Observed (min)',ylabel='Predicted (min)',title=f'Observed vs predicted — {best}'); ax.legend()
# Save/display the observed-versus-predicted chart.
finish(fig,'08_actual_predicted.png')
# Create a canvas for the residual diagnostic.
fig,ax=plt.subplots(figsize=(8,4.3))
# Plot residuals against predicted values and add a zero-error reference line.
ax.scatter(pred,residual,alpha=.6,s=21,color=BLUE); ax.axhline(0,color=AMBER,linestyle='--')
# Label the axes in minutes and name the selected model.
ax.set(xlabel='Predicted time (min)',ylabel='Residual (min)',title=f'Residuals — {best}')
# Save/display the residual plot.
finish(fig,'09_residuals.png')
# List the encoded features retained by the winning pipeline.
# Access the winning fitted pipeline by its name.
pipe=estimators[best]
# Retrieve the names of all columns produced by preprocessing, before feature selection.
feature_names=pipe.named_steps['preprocess'].get_feature_names_out()
# get_support() returns a Boolean mask marking which encoded columns were retained.
selected=pipe.named_steps['select'].get_support()
# Build the feature-ranking table from encoded names, univariate F scores and selection flags; sort largest F score first.
feature_table=pd.DataFrame({'Encoded feature':feature_names,'F score':pipe.named_steps['select'].scores_,'Selected':selected}).sort_values('F score',ascending=False)
# Show the feature table rounded for readability.
display(feature_table.round(3))
# Export the ranking to CSV.
feature_table.to_csv(OUT/'feature_selection.csv',index=False)
# Print elapsed time up to diagnostics, not the full workflow runtime.
print('Elapsed analysis seconds:',round(perf_counter()-start,2))

# 8. Learning curves: does more practice data improve the models?
# Use only the 800 training rows. In each of five folds, 160 rows are validation
# and up to 640 are available for training. Try 128, 256, 384, 512 and 640.
# Clone the already selected settings: no new grid search, no extra test-set use.
# These are exploratory curves (settings were tuned on the same training folds),
# not an independent estimate of model selection performance.
# Start a separate clock for the learning-curve calculation.
curve_start = perf_counter()
# Start an empty list for the curve results.
curve_rows = []
# Limit native numeric threads for consistent resource use.
with threadpool_limits(limits=1):
    # Loop through each already selected model configuration.
    for name, estimator in estimators.items():
        # Report progress before each learning-curve calculation.
        print('Learning curve:', name, flush=True)
        # learning_curve refits the estimator at different training sample sizes and returns sizes, training scores and validation scores.
        sizes, training_scores, validation_scores = learning_curve(
            # clone resets the fitted model and preprocessing; X_train/y_train exclude the 200 test rows; cv reuses the five-fold splitter.
            clone(estimator), X_train, y_train, cv=cv,
            # Use 20%, 40%, 60%, 80% and 100% of each fold’s 640 available training rows.
            train_sizes=[.2, .4, .6, .8, 1.0],
            # Use negative RMSE scoring and one worker.
            scoring='neg_root_mean_squared_error', n_jobs=1,
            # Shuffle the subset ordering reproducibly; error_score=raise exposes failures instead of silently substituting NaN.
            shuffle=True, random_state=42, error_score='raise')
        # Scores are negative because scikit-learn maximises scores. Turn them
        # back into positive errors (minutes); lower values are better.
        # zip pairs each sample size with its five positive training and validation RMSE values.
        for n, tr, va in zip(sizes, -training_scores, -validation_scores):
            # Append a row naming the model and number of training observations.
            curve_rows.append({'Model': name, 'Training_rows': int(n),
                               # Calculate training mean and population SD across folds.
                               'Train_RMSE_mean': tr.mean(), 'Train_RMSE_SD': tr.std(),
                               # Calculate validation mean and population SD across folds.
                               'Validation_RMSE_mean': va.mean(), 'Validation_RMSE_SD': va.std()})
# Convert the collected rows into a DataFrame.
curves = pd.DataFrame(curve_rows)
# Save the learning curve measurements in CSV form.
curves.to_csv(OUT / 'learning_curves.csv', index=False)
# Display the curve table to three decimals.
display(curves.round(3))
# Draw training and validation errors for each model; pale bands show +/- 1 fold SD.
# Create three side-by-side plot areas with one shared y-axis scale for fair visual comparison.
fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
# Pair each subplot with one model’s subset of curve rows; sort=False preserves model order.
for ax, (name, part) in zip(axes, curves.groupby('Model', sort=False)):
    # Convert the training sample sizes to a NumPy array for plotting.
    n = part.Training_rows.to_numpy()
    # Loop over training (blue) and validation (teal) results.
    for column, colour, label in [('Train', BLUE, 'Training'), ('Validation', TEAL, 'Validation')]:
        # An f-string builds the mean column name; convert it to a NumPy array.
        mean = part[f'{column}_RMSE_mean'].to_numpy()
        # Read the matching fold-standard-deviation column.
        sd = part[f'{column}_RMSE_SD'].to_numpy()
        # Plot mean errors with circular markers joined by lines.
        ax.plot(n, mean, 'o-', color=colour, label=label)
        # Shade mean ± one SD; np.maximum clips the lower band at zero because RMSE cannot be negative.
        ax.fill_between(n, np.maximum(0, mean-sd), mean+sd, color=colour, alpha=.14)
    # Label the panel and show alternate x ticks; [::2] takes every second element.
    ax.set_title(name); ax.set_xlabel('Practice rows per fold'); ax.set_xticks(n[::2]); ax.grid(alpha=.15)
# Label the shared y-axis in minutes and display the legend.
axes[0].set_ylabel('RMSE (minutes)'); axes[0].legend(loc='best')
# Add the overall title above all three panels.
fig.suptitle('Learning curves | five validation folds (mean ± SD)', fontweight='bold')
# Save/display the learning-curve chart.
finish(fig, '10_learning_curves.png')
# Report the change at the two largest sizes, without assuming the curve is flat.
# Loop through each model to report the final two training sizes.
for name, part in curves.groupby('Model', sort=False):
    # iloc[-2] and iloc[-1] select the penultimate and last rows by position (512 and 640 observations).
    a, b = part.iloc[-2], part.iloc[-1]
    # Print how mean validation RMSE changes from 512 to 640 rows; this is an error comparison, not a time benchmark.
    print(f'{name}: validation RMSE {a.Validation_RMSE_mean:.3f} at {int(a.Training_rows)} rows -> {b.Validation_RMSE_mean:.3f} at {int(b.Training_rows)} rows')
# Print seconds spent on learning curves (including table/plot work); machine speed affects this value.
print('Learning curve seconds:', round(perf_counter()-curve_start,2))
# Print cumulative elapsed time so far; the extra robustness checks have not run yet.
print('Elapsed through learning curves (seconds):', round(perf_counter()-start,2))

# 9. Additional robustness checks (fixed primary model; no test-driven tuning)
# Check physical validity. Zero is allowed for preparation time and experience.
# Create a validity-audit table; count non-positive distance values. The following rows test other basic physical constraints.
validity = pd.DataFrame([{'Check': 'Distance <= 0', 'Invalid': int((df.Distance_km <= 0).sum())},
    # Count negative preparation times; zero is allowed under this check.
    {'Check': 'Preparation < 0', 'Invalid': int((df.Preparation_Time_min < 0).sum())},
    # Count negative years of courier experience; zero is allowed.
    {'Check': 'Experience < 0', 'Invalid': int((df.Courier_Experience_yrs < 0).sum())},
    # Count non-positive delivery durations; these four tests cannot detect all implausible records.
    {'Check': 'Delivery time <= 0', 'Invalid': int((df[target] <= 0).sum())}])
# Save the validity audit.
validity.to_csv(OUT/'validity_checks.csv', index=False)
# Show the audit counts.
display(validity)
# Compare observed categories, excluding missing category labels; include counts.
# Create an empty list for the category summaries.
category_rows = []
# Loop through the four categorical feature names.
for col in cat:
    # groupby yields each observed category and its target values; absent category labels are omitted by default.
    for group, values in clean.groupby(col)[target]:
        # Record group name, count and mean delivery duration for each category.
        category_rows.append({'Feature': col, 'Group': group, 'Count': len(values), 'Mean_minutes': values.mean()})
# Convert category summaries into a table.
category_summary = pd.DataFrame(category_rows)
# Save descriptive category statistics.
category_summary.to_csv(OUT/'category_summary.csv', index=False)
# Show the category table to three decimals.
display(category_summary.round(3))
# Compare outcome distribution for rows with and without missing predictors.
# Label each training row as complete or missing at least one predictor; map replaces Boolean values with text.
missing_group = X_train.isna().any(axis=1).map({True:'Missing predictor(s)',False:'Complete predictors'})
# Group training outcomes by missingness status; calculate count, mean, median and SD; reset_index names the grouping column.
missingness = y_train.groupby(missing_group).agg(['count','mean','median','std']).reset_index(names='Group')
# Save the missingness comparison.
missingness.to_csv(OUT/'missingness_comparison.csv',index=False)
# Show the table; these group differences are descriptive rather than proof of a missing-data mechanism.
display(missingness.round(3))
# Compare one change at a time using the same five folds, on training data only.
# These are exploratory sensitivity checks, not a new model-selection round.
# Retrieve the selected Linear Regression pipeline as the reference for exploratory sensitivity checks.
reference = estimators['Linear Regression']
# Create a dictionary of variants; clone makes an unfitted copy with the same settings.
variants = {'Reference (median/mode, squared, k=12)': clone(reference),
    # Replace the numerical transformer list so distance squared is no longer included in preprocessing.
    'No distance squared': clone(reference).set_params(preprocess__transformers=[
        # Retain the original numerical columns and categorical preprocessing; the engineered column is ignored.
        ('num', clone(preprocess.transformers[0][1]), num), ('cat', clone(preprocess.transformers[1][1]), cat)]),
    # Change only the numerical imputation strategy from median to mean using the nested parameter name.
    'Mean instead of median': clone(reference).set_params(preprocess__num__imputer__strategy='mean'),
    # Change only categorical imputation to an explicit Missing label instead of the most common category.
    'Missing category instead of mode': clone(reference).set_params(preprocess__cat__imputer__strategy='constant',preprocess__cat__imputer__fill_value='Missing'),
    # Change the number of selected encoded features to eight.
    'Keep 8 encoded features': clone(reference).set_params(select__k=8),
    # Set k=all to keep every encoded feature; other settings remain fixed.
    'Keep all encoded features': clone(reference).set_params(select__k='all')}
# Create an empty list for sensitivity measurements.
checks=[]
# Limit native numeric threads while running the additional comparisons.
with threadpool_limits(limits=1):
    # Loop over each named alternative pipeline.
    for label, variant in variants.items():
        # Calculate five validation RMSE values on training data only; negate the library’s negative scoring values.
        errors = -cross_val_score(variant, X_train, y_train, cv=cv, scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise')
        # Record mean and population SD of the validation error for this alternative.
        checks.append({'Variant':label,'CV_RMSE':errors.mean(),'CV_RMSE_SD':errors.std()})
    # Compare standard model parameters with the compact tuned settings; all keep the same pipeline.
    # Start a separate list for initial-versus-tuned model results.
    tuning=[]
    # Loop through the three model specifications.
    for name, (model, grid) in specs.items():
        # Keep fitted pipeline settings as a template, but replace its model with the initial unfitted specification.
        untuned=clone(estimators[name]).set_params(model=clone(model))
        # Measure initial-configuration validation errors using the same folds.
        errors=-cross_val_score(untuned,X_train,y_train,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1,error_score='raise')
        # Store the initial mean RMSE and the previously saved tuned mean RMSE for comparison.
        tuning.append({'Model':name,'Initial_CV_RMSE':errors.mean(),'Tuned_CV_RMSE':float(results.loc[results.Model==name,'CV_RMSE'].iloc[0])})
# Convert sensitivity results into a DataFrame.
sensitivity=pd.DataFrame(checks)
# Convert the tuning comparison into a DataFrame.
tuning_comparison=pd.DataFrame(tuning)
# Save sensitivity results to CSV.
sensitivity.to_csv(OUT/'sensitivity_checks.csv',index=False)
# Save initial-versus-tuned results to CSV.
tuning_comparison.to_csv(OUT/'tuning_comparison.csv',index=False)
# Display both tables, rounded only for reading.
display(sensitivity.round(3)); display(tuning_comparison.round(3))
# Descriptive subgroup errors on the held-out test set, not a fairness certification.
# The selected model is fixed before looking at these results.
# Create a list for descriptive test-set subgroup error measurements.
subgroups=[]
# Loop over vehicle, traffic and weather categories; these are not used for new model selection.
for col in ['Vehicle_Type','Traffic_Level','Weather']:
    # Replace blank group labels by Missing for the descriptive error audit, not for retraining the model.
    labels = X_test[col].fillna('Missing')
    # unique() lists each observed subgroup in the held-out rows.
    for group in labels.unique():
        # Make a Boolean mask that selects test observations belonging to this group.
        mask=(labels==group).to_numpy()
        # Use the mask to retrieve the corresponding residuals.
        err=residual[mask]
        # Store the subgroup size, average absolute error and signed average residual; np.abs takes absolute values.
        subgroups.append({'Feature':col,'Group':group,'Count':int(mask.sum()),'MAE':np.abs(err).mean(),'Mean_residual':err.mean()})
# Build a subgroup error table.
subgroup_errors=pd.DataFrame(subgroups)
# Save the descriptive subgroup metrics.
subgroup_errors.to_csv(OUT/'subgroup_errors.csv',index=False)
# Display the error table, including sample counts so small groups are visible.
display(subgroup_errors.round(3))
# Two extra charts make the sensitivity checks and subgroup errors easier to read.
# Create a chart canvas for the sensitivity comparison.
fig,ax=plt.subplots(figsize=(9,4.5))
# Draw one horizontal bar for each variant; put the reference row at the top.
ax.barh(sensitivity.Variant,sensitivity.CV_RMSE,color=TEAL); ax.invert_yaxis()
# Label the mean validation RMSE in minutes and identify the model.
ax.set(xlabel='Mean CV RMSE (minutes)',title='Sensitivity checks — Linear Regression')
# Write the displayed RMSE on each bar.
for i,v in enumerate(sensitivity.CV_RMSE): ax.text(v+.03,i,f'{v:.2f}',va='center')
# Start the x-axis at zero and leave 12% extra space for labels.
ax.set_xlim(0,sensitivity.CV_RMSE.max()*1.12)
# Save/display the sensitivity chart.
finish(fig,'11_sensitivity.png')
# Filter the subgroup table to vehicle categories only.
vehicle=subgroup_errors[subgroup_errors.Feature=='Vehicle_Type']
# Create a chart canvas for vehicle subgroup errors.
fig,ax=plt.subplots(figsize=(8,4.3))
# Draw one bar per vehicle type; height is mean absolute error in minutes.
ax.bar(vehicle.Group,vehicle.MAE,color=BLUE)
# Label the error units and clarify that this comparison is descriptive.
ax.set(ylabel='Test MAE (minutes)',title='Descriptive error by vehicle type')
# itertuples provides row values; label each bar with its sample size n.
for i,row in enumerate(vehicle.itertuples()): ax.text(i,row.MAE+.1,f'n={row.Count}',ha='center')
# Set the vertical range from zero to 125% of the largest bar.
ax.set_ylim(0,vehicle.MAE.max()*1.25)
# Save/display the vehicle error chart.
finish(fig,'12_vehicle_errors.png')
# Print total elapsed computation and chart generation time after all robustness checks; this is not delivery time.
print('TOTAL analysis including checks (seconds):',round(perf_counter()-start,2))

# 10. Show the twelve charts only after all calculations and files are complete.
# Print the folder containing newly generated PNG files.
print('Charts saved in:', FIG)
# Only the standalone script with GUI display enabled enters this block.
if SHOW_PLOTS:
    # Explain that computations have finished and the chart windows must be closed to exit.
    print('Analysis complete. Close the chart windows to exit the programme.', flush=True)
    # show(block=True) displays the figures and waits until the windows close.
    plt.show(block=True)
    # Close remaining figure objects and release plotting resources.
    plt.close('all')
