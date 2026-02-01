import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema

# ==========================================
# 1. LOAD DATA & DEFINE MAPPING
# ==========================================
INPUT_FILE = "Master_Fraud_Results.xlsx"
df = pd.read_excel(INPUT_FILE)

# Mapping derived from your Layer and Pipeline files
feature_config = {
    'f_max_day':       {'math': 'L1_MaxDay_Math',    'score': 'f_max_day_score',    'status': 'f_max_day_suspect'},
    'f_burst':         {'math': 'L1_Burst',          'score': 'f_burst_score',      'status': 'f_burst_suspect'},
    'f_gap':           {'math': 'L1_Gap_Math',       'score': 'f_gap_score',        'status': 'f_gap_suspect'},
    'f_burner':        {'math': 'L1_Burner_Math',    'score': 'f_burner_score',     'status': 'f_burner_suspect'},
    'f_authority':     {'math': 'L1_Authority',      'score': 'f_authority_score',  'status': 'f_authority_suspect'},
    'f_copy':          {'math': 'L2_Copy_Math',      'score': 'f_copy_score',       'status': 'f_copy_suspect'},
    'f_style':         {'math': 'L2_Style_Math',     'score': 'f_style_score',      'status': 'f_style_suspect'},
    'f_caps':          {'math': 'L2_Caps_Math',      'score': 'f_caps_score',       'status': 'f_caps_suspect'},
    'f_noise':         {'math': 'L2_Noise_Math',     'score': 'f_noise_score',      'status': 'f_noise_suspect'},
    'f_rich':          {'math': 'L2_Rich_Math',      'score': 'f_rich_score',       'status': 'f_rich_suspect'},
    'f_abstr':         {'math': 'L2_Abstr_Math',     'score': 'f_abstr_score',      'status': 'f_abstr_suspect'},
    'f_pronoun':       {'math': 'L2_Pronoun_Math',   'score': 'f_pronoun_score',    'status': 'f_pronoun_suspect'},
    'f_hype':          {'math': 'L2_Hype_Math',      'score': 'f_hype_score',       'status': 'f_hype_suspect'},
    'f_pos':           {'math': 'L3_Pos_Math',       'score': 'f_pos_score',        'status': 'f_pos_suspect'},
    'f_neg':           {'math': 'L3_Neg_Math',       'score': 'f_neg_score',        'status': 'f_neg_suspect'},
    'f_extreme':       {'math': 'L3_Extreme_Math',   'score': 'f_extreme_score',    'status': 'f_extreme_suspect'},
    'f_dev':           {'math': 'L3_Dev',            'score': 'f_dev_score',        'status': 'f_dev_suspect'},
    'f_sentiment':     {'math': 'L3_Sentiment_Math', 'score': 'f_sentiment_score',  'status': 'f_sentiment_suspect'},
    'f_weight_dev':    {'math': 'L4_WeightDev',      'score': 'f_weight_dev_score', 'status': 'f_weight_dev_suspect'},
    'f_hit_extremist': {'math': 'L4_OneHit',         'score': 'f_hit_extremist_score', 'status': 'f_hit_extremist_suspect'},
    'f_repeat_rapid':  {'math': 'L4_Rapid',          'score': 'f_repeat_rapid_score', 'status': 'f_repeat_rapid_suspect'},
    'f_fresh':         {'math': 'L4_Freshness',      'score': 'f_fresh_score',      'status': 'f_fresh_suspect'},
    'f_loc_dist':      {'math': 'L5_Loc',            'score': 'f_loc_dist_score',   'status': 'f_loc_dist_suspect'},
    'f_conflict':      {'math': 'L5_Conflict',       'score': 'f_conflict_score',   'status': 'f_conflict_suspect'},
    'f_local_sim':     {'math': 'L5_Sim_Score',      'score': 'f_local_sim_score',  'status': 'f_local_sim_suspect'}
}

def normalize_series(s):
    if s.max() == s.min(): return s * 0 
    return (s - s.min()) / (s.max() - s.min())

# ==========================================
# 2. PHASE 1: SUB-WEIGHTS & UNIFICATION
# ==========================================
print("--- ⚡ Phase 1: Unifying Features via Variance ---")
temp_results = {}

for feat, cols in feature_config.items():
    available = [c for c in cols.values() if c in df.columns]
    if not available: continue
    
    sub_df = df[available].copy()
    for c in sub_df.columns:
        sub_df[c] = normalize_series(sub_df[c].astype(float))
    
    vars = sub_df.var().fillna(0)
    w = vars / vars.sum() if vars.sum() != 0 else np.array([1/len(available)]*len(available))
    temp_results[f"{feat}_Unified"] = (sub_df * w.values).sum(axis=1)

# De-fragment: Join all unified columns at once
unified_df = pd.DataFrame(temp_results)
unified_list = list(temp_results.keys())

# ==========================================
# 3. PHASE 2: GLOBAL ENTROPY WEIGHTS (a_k)
# ==========================================
print("--- ⚡ Phase 2: Global Entropy Weighting ---")
u_df_shifted = unified_df + 1e-9
p_matrix = u_df_shifted / u_df_shifted.sum(axis=0)
entropy = -(1/np.log(len(df))) * (p_matrix * np.log(p_matrix)).sum(axis=0)
ak_weights = (1 - entropy) / (1 - entropy).sum()

# Calculate score but don't add to main df yet
final_scores = (unified_df * ak_weights.values).sum(axis=1) / ak_weights.sum()

# ==========================================
# 4. PHASE 3: AUTOMATED THRESHOLDING
# ==========================================
print("--- ⚡ Phase 3: Automated Multi-Threshold Discovery ---")
scores = final_scores.values

t_sigma = np.mean(scores) + (2 * np.std(scores))
t_p95 = np.percentile(scores, 95)
t_abs = 0.50

kde = gaussian_kde(scores)
x_vals = np.linspace(0, 1, 1000)
y_vals = kde(x_vals)
min_indices = argrelextrema(y_vals, np.less)[0]
valleys = x_vals[min_indices]
filtered_valleys = [v for v in valleys if 0.25 < v < 0.9]
t_gap = filtered_valleys[np.argmin(kde(filtered_valleys))] if filtered_valleys else 0.50

t_final = (t_sigma + t_p95 + t_abs + t_gap) / 4

# ==========================================
# 5. FINAL ASSEMBLY & SAVE
# ==========================================
# Create a single summary dataframe for new columns
new_cols = unified_df.copy()
new_cols['Final_Spam_Score'] = final_scores
new_cols['Final_Verdict'] = final_scores.apply(lambda x: 'Fake' if x >= t_final else 'Authentic')

# Concat everything to the original dataframe once
df_final = pd.concat([df, new_cols], axis=1)
df_final.to_excel("Finalized_Spam_Results_Consensus.xlsx", index=False)

# VISUALIZATION

plt.figure(figsize=(10, 6))
plt.hist(scores, bins=100, color='skyblue', alpha=0.6, label='Distribution')
plt.axvline(t_final, color='red', linewidth=3, label=f'CONSENSUS THRESHOLD: {t_final:.3f}')
plt.title(f"Final Spam Score Distribution (Threshold: {t_final:.3f})")
plt.legend(); plt.show()

print(f"\n✅ Done! Final Threshold: {t_final:.4f}")
print(f"Total Reviews Flagged as Fake: {np.sum(scores >= t_final)}")