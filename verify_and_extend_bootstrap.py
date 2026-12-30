from zipfile import ZipFile
from pathlib import Path
import hashlib, json, argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

parser=argparse.ArgumentParser(description='Verify archived predictions and compute additional paired stratified bootstrap comparisons. No models are trained.')
parser.add_argument('archive',help='Path to original GC_IEEE_Explainable_ML_Analysis_Final.zip')
parser.add_argument('--output',default='paired_audit',help='Directory for aggregate analysis outputs')
args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
z=ZipFile(args.archive)
assert z.testzip() is None
manifest=pd.read_csv(z.open('SHA256_MANIFEST.csv'))
assert all(hashlib.sha256(z.read(r.File)).hexdigest()==r.SHA256 for r in manifest.itertuples())
print(f'All {len(manifest)} manifest entries verified.')
read=lambda n:pd.read_csv(z.open(n))
d=read('01_ANALYSIS_DATASET_N704.csv');split=read('02_TRAIN_TEST_SPLIT_ASSIGNMENTS.csv');test=read('12_PATIENT_LEVEL_TEST_PREDICTIONS.csv');oof=read('09_TRAINING_OOF_PREDICTIONS.csv');results=read('10_FINAL_TEST_RESULTS_9_CONFIGURATIONS.csv');cvres=read('04_CV_RESULTS_9_CONFIGURATIONS.csv');foldres=read('05_PAIRED_CV_FOLD_RESULTS.csv');thresholds=read('08_FROZEN_TRAINING_OOF_THRESHOLDS.csv');oldci=read('13_BOOTSTRAP_95CI_SUMMARY.csv');oldboots=read('14_BOOTSTRAP_5000_REPLICATES.csv');cfg=json.loads(z.read('16_ANALYSIS_CONFIGURATION.json'))
tr,te=train_test_split(d.index,test_size=.30,random_state=cfg['random_state'],stratify=d.GastricCancer)
assert set(tr)==set(split.loc[split.Dataset_Split=='Training','Analysis_Row_Index'])
assert set(te)==set(split.loc[split.Dataset_Split=='Test','Analysis_Row_Index'])
assert d.drop(columns='GastricCancer').duplicated().sum()==0
assert (split.sort_values('Analysis_Row_Index').GastricCancer.to_numpy()==d.GastricCancer.to_numpy()).all()
models=cfg['models'];panels=['Routine','Tumor_Markers','Combined'];keys=[(a,b) for a in panels for b in models]
y=d.loc[sorted(te),'GastricCancer'].to_numpy();probs={};oof_prob={};computed=[];computed_cv=[];computed_folds=[];threshold_errors=[];folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=cfg['random_state']).split(tr,d.loc[tr,'GastricCancer']))
for panel,model in keys:
 g=test[(test.Panel==panel)&(test.Model==model)].sort_values('Original_Index');oo=oof[(oof.Panel==panel)&(oof.Model==model)].set_index('Original_Index');assert len(g)==len(te) and len(oo)==len(tr); assert np.array_equal(g.Original_Index.to_numpy(),sorted(te));assert np.array_equal(g.True_Label.to_numpy(),y);assert set(oo.index)==set(tr);assert (oo.True_Label==oo.index.map(d.GastricCancer)).all();
 p=probs[(panel,model)]=g.Probability.to_numpy(); pred=g.Predicted_Label.to_numpy();t=float(g.Frozen_Threshold.iloc[0]);assert g.Frozen_Threshold.nunique()==1 and np.array_equal((p>=t).astype(int),pred)
 tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 computed.append(dict(Panel=panel,Model=model,Threshold=t,ROC_AUC=roc_auc_score(y,p),PR_AUC=average_precision_score(y,p),Brier_Score=brier_score_loss(y,p),Accuracy=accuracy_score(y,pred),Balanced_Accuracy=balanced_accuracy_score(y,pred),F1=f1_score(y,pred),Precision_PPV=precision_score(y,pred),NPV=tn/(tn+fn),Sensitivity=recall_score(y,pred),Specificity=recall_score(y,pred,pos_label=0),TP=tp,FP=fp,TN=tn,FN=fn))
 op=oo.loc[tr,'OOF_Probability'].to_numpy();oy=d.loc[tr,'GastricCancer'].to_numpy();oof_prob[(panel,model)]=op
 fpr,tpr,tt=roc_curve(oy,op);finite=np.isfinite(tt);t2=tt[finite][np.argmax((tpr-fpr)[finite])];threshold_errors.append(abs(t2-t))
 fa=[];fpv=[]
 for i,(_,va) in enumerate(folds,1):
  a=roc_auc_score(oy[va],op[va]);b=average_precision_score(oy[va],op[va]);fa.append(a);fpv.append(b);computed_folds.append(dict(Panel=panel,Model=model,Fold=i,AUC=a,AP=b))
 computed_cv.append(dict(Panel=panel,Model=model,ROC_AUC_mean=np.mean(fa),ROC_AUC_SD=np.std(fa,ddof=1),PR_AUC_mean=np.mean(fpv),PR_AUC_SD=np.std(fpv,ddof=1)))
ct=pd.DataFrame(computed).set_index(['Panel','Model']).sort_index();orig=results.set_index(['Panel','Model']).sort_index();err=(ct-orig[ct.columns]).abs();print('Held-out metric max absolute discrepancy:',err.max().max());assert err.max().max()<1e-12
cc=pd.DataFrame(computed_cv).set_index(['Panel','Model']).sort_index();origcv=cvres.set_index(['Panel','Model']).sort_index();cverr=(cc-origcv[cc.columns]).abs().max().max();print('CV AUC/AP means and SDs max discrepancy:',cverr);assert cverr<1e-12
print('Reconstructed OOF threshold max absolute discrepancy:',max(threshold_errors));assert max(threshold_errors)<1e-12
f=pd.DataFrame(computed_folds); piv=f.pivot(index=['Model','Fold'],columns='Panel',values=['AUC','AP']);saved=foldres.set_index(['Model','Fold']).sort_index();print('Paired fold comparisons max discrepancy:', max(np.abs(piv[('AUC','Routine')]-saved.Routine_ROC_AUC).max(),np.abs(piv[('AUC','Combined')]-saved.Combined_ROC_AUC).max(),np.abs(piv[('AP','Routine')]-saved.Routine_PR_AUC).max(),np.abs(piv[('AP','Combined')]-saved.Combined_PR_AUC).max()))
# Generate exactly the same stratified draws as the original analysis.
rng=np.random.default_rng(cfg['bootstrap_seed']);negative=np.flatnonzero(y==0);positive=np.flatnonzero(y==1);B=cfg['bootstrap_replicates'];W=np.empty((B,len(y)),dtype=np.int16)
for i in range(B):
 idx=np.concatenate([rng.choice(negative,len(negative),replace=True),rng.choice(positive,len(positive),replace=True)]);W[i]=np.bincount(idx,minlength=len(y))

def bootstrap_metrics(p):
 # Exact weighted empirical AUC and average precision, handling ties by score groups.
 order=np.argsort(p,kind='stable');ps=p[order];ys=y[order];w=W[:,order];starts=np.r_[0,np.flatnonzero(np.diff(ps))+1]
 pcount=np.add.reduceat(w*ys,starts,axis=1);ncount=np.add.reduceat(w*(1-ys),starts,axis=1)
 auc=np.sum(pcount*(np.cumsum(ncount,axis=1)-0.5*ncount),axis=1)/(len(negative)*len(positive))
 pc=pcount[:,::-1];nc=ncount[:,::-1];tp=np.cumsum(pc,axis=1);tot=tp+np.cumsum(nc,axis=1);precision=np.divide(tp,tot,out=np.zeros_like(tp,dtype=float),where=tot>0);ap=np.sum(pc*precision,axis=1)/len(positive)
 brier=W@((p-y)**2)/len(y)
 return {'ROC_AUC':auc,'AP':ap,'Brier':brier}
boot={k:bootstrap_metrics(v) for k,v in probs.items()}
r=boot['Routine','XGBoost'];c=boot['Combined','XGBoost'];l=boot['Combined','Logistic Regression'];reconstructed={'Routine_XGB_AUC':r['ROC_AUC'],'Combined_XGB_AUC':c['ROC_AUC'],'Delta_AUC_Combined_minus_Routine':c['ROC_AUC']-r['ROC_AUC'],'Routine_XGB_PR_AUC':r['AP'],'Combined_XGB_PR_AUC':c['AP'],'Delta_PR_Combined_minus_Routine':c['AP']-r['AP'],'Routine_XGB_Brier':r['Brier'],'Combined_XGB_Brier':c['Brier'],'Delta_Brier_Combined_minus_Routine':c['Brier']-r['Brier'],'Combined_LR_AUC':l['ROC_AUC'],'Combined_XGB_minus_LR_AUC':c['ROC_AUC']-l['ROC_AUC']}
raw=pd.DataFrame(reconstructed);e=(raw-oldboots).abs().max().max();print('Recomputed all 55,000 original bootstrap statistics; max discrepancy:',e);assert e<1e-12
cierr=max(abs(np.percentile(v,[2.5,97.5])-oldci.loc[oldci.Metric==k,['CI_2.5%','CI_97.5%']].to_numpy()).max() for k,v in reconstructed.items());print('Recomputed original confidence interval bounds; max discrepancy:',cierr);assert cierr<1e-12
# Additional post-hoc comparisons from the SAME fixed held-out predictions and SAME bootstrap draws.
rows=[]
metric_col={'ROC_AUC':'ROC_AUC','AP':'PR_AUC','Brier':'Brier_Score'}
for model in models:
 for m,cname in metric_col.items():
  delta=boot['Combined',model][m]-boot['Routine',model][m]
  b=ct.loc[('Routine',model),cname];a=ct.loc[('Combined',model),cname]; lo,hi=np.percentile(delta,[2.5,97.5]); rows.append(dict(Comparison='Combined minus Routine',Model=model,Metric=m,Reference=b,Augmented=a,Difference=a-b,Lower95=lo,Upper95=hi,Role='Original primary' if model=='XGBoost' and m=='ROC_AUC' else ('Original secondary' if model=='XGBoost' else 'Additional exploratory')))
# Complexity contrasts use Combined panel only; LR reference, positive AUC difference favors comparator.
for comparator in ['XGBoost','Random Forest']:
 for m,cname in metric_col.items():
  delta=boot['Combined',comparator][m]-boot['Combined','Logistic Regression'][m];b=ct.loc[('Combined','Logistic Regression'),cname];a=ct.loc[('Combined',comparator),cname];lo,hi=np.percentile(delta,[2.5,97.5]);rows.append(dict(Comparison=f'{comparator} minus Logistic Regression (Combined)',Model=comparator,Metric=m,Reference=b,Augmented=a,Difference=a-b,Lower95=lo,Upper95=hi,Role='Original secondary' if comparator=='XGBoost' and m=='ROC_AUC' else 'Additional exploratory'))
new=pd.DataFrame(rows);print('\nEXPLORATORY COMPARISON RESULTS\n',new.round(4).to_string(index=False));new.to_csv(out/'paired_comparisons.csv',index=False)
print('Additional comparisons are exploratory; percentile CIs are nominal, not multiplicity-adjusted.')
