import pandas as pd

# 1. Load your data
df = pd.read_excel('Annotate Dataset copy.xlsx')

# 2. Clean labels
df['A1'] = df['Annotater1'].astype(str).str.strip().str.upper()
df['A2'] = df['Annotater2'].astype(str).str.strip().str.upper()

# 3. Calculate Chance Agreement (Pe) for the whole group of 1000
N = len(df)
pe_fake = (len(df[df['A1'] == 'F']) / N) * (len(df[df['A2'] == 'F']) / N)
pe_true = (len(df[df['A1'] == 'T']) / N) * (len(df[df['A2'] == 'T']) / N)
Pe = pe_fake + pe_true

# 4. Calculate the Pointwise Kappa Score for each row
# This gives you the floating point values you're looking for
df['Kappa_Score_Per_Review'] = df.apply(
    lambda row: (1 - Pe) / (1 - Pe) if row['A1'] == row['A2'] else (0 - Pe) / (1 - Pe), 
    axis=1
)

# 5. Save it
df.to_excel('TripAdvisor_Kappa_Results.xlsx', index=False)

print(f"Process complete. Total Pe: {Pe:.4f}")
print("Check the 'Kappa_Score_Per_Review' column in your new file.")