import pandas as pd
import numpy as np

def normalize_series(s):
    """Min-Max Normalization to [0, 1] range."""
    if s.max() == s.min():
        return s * 0 
    return (s - s.min()) / (s.max() - s.min())

def calculate_entropy_weights(df):
    """Calculates Global Weights (a_k) using Entropy Weight Method."""
    shifted_df = df + 1e-9
    p_matrix = shifted_df / shifted_df.sum(axis=0)
    n = len(df)
    k = 1 / np.log(n)
    entropy = -k * (p_matrix * np.log(p_matrix)).sum(axis=0)
    divergence = 1 - entropy
    weights = divergence / divergence.sum()
    return weights

# 1. Load your master data
INPUT_FILE = "Master_Fraud_Results.xlsx"
df = pd.read_excel(INPUT_FILE)

# 2. Exact Mapping Configuration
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

# --- ⚡ Phase 1: Calculating Sub-Weights (w) via Variance ---
print("--- ⚡ Phase 1: Calculating Sub-Weights (w) via Variance ---")
new_unified_cols = {}

for feat_name, col_map in feature_config.items():
    available_cols = [c for c in col_map.values() if c in df.columns]
    if not available_cols: continue
    
    sub_df = df[available_cols].copy()
    for c in sub_df.columns:
        sub_df[c] = normalize_series(sub_df[c].astype(float))
    
    variances = sub_df.var().fillna(0)
    w = variances / variances.sum() if variances.sum() != 0 else np.array([1/len(available_cols)] * len(available_cols))
    
    # Collect instead of inserting directly to avoid fragmentation
    new_unified_cols[f"{feat_name}_Unified"] = (sub_df * w.values).sum(axis=1)

# Join all unified columns at once
df = pd.concat([df, pd.DataFrame(new_unified_cols)], axis=1)
unified_features = list(new_unified_cols.keys())

# --- ⚡ Phase 2: Calculating Global Weights (a_k) via Entropy ---
print("--- ⚡ Phase 2: Calculating Global Weights (a_k) via Entropy ---")
unified_df = df[unified_features]
ak_weights = calculate_entropy_weights(unified_df)

# Final calculation
df['Final_Spam_Score'] = (unified_df * ak_weights.values).sum(axis=1) / ak_weights.sum()

# Save
OUTPUT_FILE = "Finalized_Unsupervised_Spam_Scores.xlsx"
df.to_excel(OUTPUT_FILE, index=False)

print(f"\n--- ✅ Weighting Complete on {len(df)} rows ---")
print("Top 5 Global Weights (a_k):")
print(ak_weights.sort_values(ascending=False).head(5))