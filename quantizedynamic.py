import pandas as pd
import numpy as np

# Load the data
loan_data = pd.read_csv('Task 3 and 4_Loan_Data.csv')
print(f"Loan data loaded: {loan_data.shape[0]} rows, {loan_data.shape[1]} columns")
print(f"FICO score range: {loan_data['fico_score'].min()} to {loan_data['fico_score'].max()}")
# Analyze the FICO score distribution
# Group data by FICO score
fico_counts = loan_data.groupby('fico_score')['default'].agg(['count', 'sum']).reset_index()
fico_counts.columns = ['fico_score', 'n', 'k']
fico_counts = fico_counts.sort_values('fico_score')
# Extract values for DP
n_values = fico_counts['n'].values
k_values = fico_counts['k'].values
scores = fico_counts['fico_score'].values
m = len(scores)
# Function to calculate log-likelihood for a bucket from index i to j (inclusive)
def bucket_ll(i, j):
    ni = np.sum(n_values[i:j+1])
    ki = np.sum(k_values[i:j+1])
    if ni == 0:
        return 0
    pi = ki / ni
    res = 0
    if ki > 0:
        res += ki * np.log(pi)
    if ni - ki > 0:
        res += (ni - ki) * np.log(1 - pi)
    return res
# Precompute bucket log-likelihoods
ll_matrix = np.zeros((m, m))
for i in range(m):
    for j in range(i, m):
        ll_matrix[i, j] = bucket_ll(i, j)
# DP
# dp[b][j] is the max log-likelihood for b buckets using first j scores (0 to j)
# b: 1 to 10
# j: 0 to m-1
num_buckets = 10
dp = np.full((num_buckets + 1, m), -np.inf)
parent = np.zeros((num_buckets + 1, m), dtype=int)
# Base case: 1 bucket
for j in range(m):
    dp[1, j] = ll_matrix[0, j]
# Filling DP table
for b in range(2, num_buckets + 1):
    for j in range(b - 1, m):
        for i in range(b - 2, j):
            # Previous b-1 buckets end at i, current bucket is [i+1, j]
            val = dp[b-1, i] + ll_matrix[i+1, j]
            if val > dp[b, j]:
                dp[b, j] = val
                parent[b, j] = i
# Backtrack to find boundaries
boundaries = []
curr_j = m - 1
for b in range(num_buckets, 0, -1):
    prev_j = parent[b, curr_j]
    if b == 1:
        boundaries.append(scores[0])
    else:
        # The bucket ends at curr_j, starts at prev_j + 1
        # The boundary score between this bucket and the next is scores[curr_j]
        # Store the score at which a bucket starts
        boundaries.append(scores[prev_j + 1])
    curr_j = prev_j
boundaries.reverse()
# Add the final score to close the last bucket
boundaries.append(850) # Use 850 as the standard upper bound or scores[-1]
# Display buckets with counts and default probability
bucket_info = []
for i in range(len(boundaries) - 1):
    start = boundaries[i]
    end = boundaries[i+1]
    if i == len(boundaries) - 2:
        mask = (loan_data['fico_score'] >= start) & (loan_data['fico_score'] <= end)
    else:
        mask = (loan_data['fico_score'] >= start) & (loan_data['fico_score'] < end)
    # Calculate n, k, and PD for this bucket
    n = loan_data[mask].shape[0]
    k = loan_data[mask]['default'].sum()
    p = k / n if n > 0 else 0
    bucket_info.append({
        'Rating': i + 1,
        'FICO Range': f"{start}-{end-1 if i < len(boundaries) - 2 else end}",
        'n': n,
        'k': k,
        'PD': p
    })
# Display bucket information
bucket_df = pd.DataFrame(bucket_info)
# Recalculate with potential forced boundary at 600 or just global.
# View the global 10-bucket again.
# Boundaries: [408, 521, 553, 581, 612, 650, 697, 733, 753, 754, 850]
# Adjust for the 300-850 range and Rating 1 = Best.
final_boundaries = [300, 521, 553, 581, 612, 650, 697, 733, 753, 754, 851]
# Note: 851 to include 850 in the last bucket.
# Reverse indices, Rating 1 should be the highest FICO.
ratings = []
for i in range(10):
    start = final_boundaries[i]
    end = final_boundaries[i+1]
    mask = (loan_data['fico_score'] >= start) & (loan_data['fico_score'] < end)
    n = loan_data[mask].shape[0]
    k = loan_data[mask]['default'].sum()
    p = k / n if n > 0 else 0
    ratings.append({
        'Start': start,
        'End': end - 1,
        'n': n,
        'k': k,
        'PD': p
    })
# Sort ratings by PD ascending (best to worst)
ratings.sort(key=lambda x: x['PD'])
for i, r in enumerate(ratings):
    r['Rating'] = i + 1
# Display
res_df = pd.DataFrame(ratings)[['Rating', 'Start', 'End', 'n', 'k', 'PD']]
# Split scores into two groups
mask_low = scores <= 600
mask_high = scores > 600
# For low scores
scores_low = scores[mask_low]
n_low = n_values[mask_low]
k_low = k_values[mask_low]
# For high scores
scores_high = scores[mask_high]
n_high = n_values[mask_high]
k_high = k_values[mask_high]
# Solve DP for a given set of scores, n, k, and number of buckets
def solve_dp(scores_sub, n_sub, k_sub, num_buckets):
    m_sub = len(scores_sub)
    if m_sub == 0: return [], -np.inf
    # Precompute LL for this subproblem
    ll_sub = np.zeros((m_sub, m_sub))
    for i in range(m_sub):
        for j in range(i, m_sub):
            ni = np.sum(n_sub[i:j+1])
            ki = np.sum(k_sub[i:j+1])
            if ni == 0:
                ll_sub[i, j] = 0
            else:
                pi = ki / ni
                val = 0
                if ki > 0: val += ki * np.log(pi)
                if ni - ki > 0: val += (ni - ki) * np.log(1 - pi)
                ll_sub[i, j] = val
    # DP for this subproblem 
    dp_sub = np.full((num_buckets + 1, m_sub), -np.inf)
    parent_sub = np.zeros((num_buckets + 1, m_sub), dtype=int)
    # Base case
    for j in range(m_sub):
        dp_sub[1, j] = ll_sub[0, j]
    # Fill DP table
    for b in range(2, num_buckets + 1):
        for j in range(b-1, m_sub):
            for i in range(b-2, j):
                val = dp_sub[b-1, i] + ll_sub[i+1, j]
                if val > dp_sub[b, j]:
                    dp_sub[b, j] = val
                    parent_sub[b, j] = i
    # Backtrack
    bounds = []
    curr_j = m_sub - 1
    for b in range(num_buckets, 0, -1):
        prev_j = parent_sub[b, curr_j]
        bounds.append(scores_sub[prev_j + 1] if b > 1 else scores_sub[0])
        curr_j = prev_j
    bounds.reverse()
    return bounds, dp_sub[num_buckets, m_sub - 1]
# Solve DP for both groups
low_bounds, low_ll = solve_dp(scores_low, n_low, k_low, 5)
high_bounds, high_ll = solve_dp(scores_high, n_high, k_high, 5)
# Combine boundaries and add global limits
all_bounds = sorted(list(set(low_bounds + high_bounds + [300, 851])))
# Check buckets
buckets_55 = []
for i in range(len(all_bounds) - 1):
    start = all_bounds[i]
    end = all_bounds[i+1]
    mask = (loan_data['fico_score'] >= start) & (loan_data['fico_score'] < end)
    n = loan_data[mask].shape[0]
    k = loan_data[mask]['default'].sum()
    p = k / n if n > 0 else 0
    buckets_55.append({'Start': start, 'End': end-1, 'n': n, 'k': k, 'PD': p})
# Display 5+5 buckets
df_55 = pd.DataFrame(buckets_55)
print("\nBucket Rating Summary:")
print(df_55)
# Save bucket information to CSV
df_55.to_csv('bucket_ratings.csv', index=False)
print("\n✓ Bucket ratings saved to 'bucket_ratings.csv'")
# Merge bucket ratings with original loan data
# Mapping function to assign ratings based on FICO score
def assign_rating(fico_score):
    for idx, row in df_55.iterrows():
        if row['Start'] <= fico_score < row['End'] + 1:
            # Find the rating for this bucket
            return row['Start']  # Using Start as identifier, or we can add Rating column
    return None
# Add bucket start and PD columns to original data
loan_data['bucket_start'] = loan_data['fico_score'].apply(
    lambda x: next((row['Start'] for idx, row in df_55.iterrows() 
                   if row['Start'] <= x < row['End'] + 1), None)
)
loan_data['pd'] = loan_data['bucket_start'].map(
    df_55.set_index('Start')['PD'].to_dict()
)
# Add FICO range
loan_data['fico_range'] = loan_data['bucket_start'].map(
    lambda x: next((f"{row['Start']}-{row['End']}" for idx, row in df_55.iterrows() 
                   if row['Start'] == x), None)
)
# Save merged data to CSV
loan_data.to_csv('loan_data_with_ratings.csv', index=False)
print("✓ Merged loan data saved to 'loan_data_with_ratings.csv'")
print(f"\nMerged data columns: {list(loan_data.columns)}")
print("\nSample of merged data (first 5 rows):")
print(loan_data[['fico_score', 'default', 'bucket_start', 'fico_range', 'pd']].head())
