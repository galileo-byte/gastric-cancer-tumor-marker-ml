from zipfile import ZipFile
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

parser=argparse.ArgumentParser(description='Exploratory repeated-CV sensitivity analysis in the original development partition only. No holdout model or outcome is used for evaluation.')
parser.add_argument('archive');parser.add_argument('--output',default='development_sensitivity');args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
with ZipFile(args.archive) as z:
    d=pd.read_csv(z.open('01_ANALYSIS_DATASET_N704.csv'));s=pd.read_csv(z.open('02_TRAIN_TEST_SPLIT_ASSIGNMENTS.csv'));cfg=json.loads(z.read('16_ANALYSIS_CONFIGURATION.json'))
# Restrict explicitly to the archived development assignment before fitting or scoring.
train_ids=s.loc[s.Dataset_Split=='Training','Analysis_Row_Index'].to_numpy();assert len(train_ids)==492 and len(set(train_ids))==492
X=d.loc[train_ids,cfg['combined_features']].reset_index(drop=True);y=d.loc[train_ids,'GastricCancer'].reset_index(drop=True);assert (y.value_counts().sort_index().to_numpy()==[217,275]).all()
r=cfg['routine_features'];t=cfg['tumor_marker_features'];demog=['Gender','AgeCode'];routine_labs=[c for c in r if c not in demog]
panels={'Demographics only':demog,'Routine labs only':routine_labs,'Routine (including demographics)':r,'Combined without demographics':routine_labs+t,'Combined (including demographics)':r+t}
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=20261229);records=[]
for j,(fit,val) in enumerate(cv.split(X,y)):
    for name,features in panels.items():
        pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',RobustScaler()),('model',LogisticRegression(C=1,solver='liblinear',max_iter=5000,random_state=42))])
        pipe.fit(X.iloc[fit][features],y.iloc[fit]);p=pipe.predict_proba(X.iloc[val][features])[:,1];records.append({'Repeat':j//5+1,'Fold':j%5+1,'Panel':name,'ROC_AUC':roc_auc_score(y.iloc[val],p),'AP':average_precision_score(y.iloc[val],p),'Brier':brier_score_loss(y.iloc[val],p)})
fold=pd.DataFrame(records);fold.to_csv(out/'development_sensitivity_fold_results.csv',index=False);repeat=fold.groupby(['Repeat','Panel'],as_index=False)[['ROC_AUC','AP','Brier']].mean();repeat.to_csv(out/'development_sensitivity_repeat_means.csv',index=False)
summary=repeat.groupby('Panel').agg(Mean_ROC_AUC=('ROC_AUC','mean'),SD_ROC_AUC_between_repeat_means=('ROC_AUC','std'),Min_repeat_mean_AUC=('ROC_AUC','min'),Max_repeat_mean_AUC=('ROC_AUC','max'),Mean_AP=('AP','mean'),Mean_Brier=('Brier','mean')).reset_index();summary.to_csv(out/'development_sensitivity_panel_summary.csv',index=False)
pairs=[('Combined (including demographics)','Routine (including demographics)'),('Combined without demographics','Routine labs only'),('Routine (including demographics)','Demographics only'),('Combined (including demographics)','Combined without demographics')];wide=fold.pivot(index=['Repeat','Fold'],columns='Panel',values='ROC_AUC');pair_records=[]
for a,b in pairs:
    dif=wide[a]-wide[b];per_repeat=dif.groupby(level='Repeat').mean();pair_records.append({'Comparison':f'{a} minus {b}','Mean_delta_AUC':dif.mean(),'SD_delta_between_repeat_means':per_repeat.std(),'Min_repeat_mean_delta':per_repeat.min(),'Max_repeat_mean_delta':per_repeat.max(),'Positive_folds_of_50':int((dif>0).sum()),'Positive_repeat_means_of_10':int((per_repeat>0).sum())})
pair=pd.DataFrame(pair_records);pair.to_csv(out/'development_sensitivity_paired_summary.csv',index=False)
print('All 50 validation folds and all model fits restricted to 492 archived development records.');print('Exploratory descriptive analysis; correlated folds/repeats are not treated as independent samples for inference.');print('\n',summary.round(4).to_string(index=False));print('\n',pair.round(4).to_string(index=False))
