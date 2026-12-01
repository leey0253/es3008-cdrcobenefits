"""
UPDATED F1 CALCULATION: 
  included both predicted positives AND predicted negatives
  human_verified: is model-assigned=true/false correct or wrong?
    manually verified row-by-row
  y_pred: is assigned category correct or wrong?
    computed in this script
    
How to run: 
step 1: first run corresponding co-benefit pipeline script
step 2: in ..._category_long.csv output, add a human_verified column and fill in
        1 or 0 (human ground truth: 1 = truly belongs to category, 0 = does not belong)
        for a sample of rows (including both assigned=True and assigned=False rows
        if you want TN and FN included in recall/F1).
        even if sentence doesn't say OAE -> co-benefit A, but rather says OAE prevents co-benefit A,
        the sentence is still taken as relevant as long as it engages co-benefit A
step 3: update csv_path and run the below line in terminal

RUN in terminal - no need to change path here
    A:/school/NTU/ES3008/miniconda/python.exe "A:/school/NTU/ES3008/sbert files/cobenefits/oae_cobenefits_results/f1_oae_cobenefits.py"

"""
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# update path accordingly
csv_path = "A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results_exp/daccs_cobenefits_paper_category_long_EXP.csv"
df = pd.read_csv(csv_path)

# Keep only manually verified rows (1 = model got it right, 0 = model got it wrong)
verified_df = df[df["human_verified"].isin([0, 1])].copy()

if len(verified_df) == 0:
  print("Error: No rows found with 'human_verified' filled out as 1 or 0 yet!")
else:
  # Model prediction: 1 if assigned == TRUE, else 0
  y_pred = (
      verified_df["assigned"]
      .astype(str)
      .str.strip()
      .str.lower()
      .isin(["true", "1"])
      .astype(int)
  )

  # Human correctness flag: 1 = model was right, 0 = model was wrong
  is_correct = verified_df["human_verified"].astype(int)

  # Actual category ground truth (y_true):
  # - If assigned=1 and right (1) -> actually belongs (1) [TP]
  # - If assigned=1 and wrong (0) -> does not belong (0) [FP]
  # - If assigned=0 and right (1) -> does not belong (0) [TN]
  # - If assigned=0 and wrong (0) -> actually belongs (1) [FN]
  y_true = [
      1 if (p == 1 and c == 1) or (p == 0 and c == 0) else 0
      for p, c in zip(y_pred, is_correct)
  ]

  tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
  precision, recall, f1, _ = precision_recall_fscore_support(
      y_true, y_pred, average="binary", zero_division=0
  )

  print(
      f"--- Evaluation Results (Sample size: {len(verified_df)} rows) ---"
  )
  print(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
  print(f"Precision : {precision:.2f}")
  print(f"Recall    : {recall:.2f}")
  print(f"F1 Score  : {f1:.2f}")
