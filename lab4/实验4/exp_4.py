"""实验四：分层采样、朴素贝叶斯与手写数字分类评价。"""
from pathlib import Path
import argparse
import os
import csv
import hashlib
import json
import platform
import sys
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'outputs' / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SMOOTHING = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1]
plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False, 'font.size':11, 'figure.dpi':120})


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_data(path):
    raw = np.loadtxt(path)
    if raw.ndim != 2 or raw.shape[1] != 266 or not np.isfinite(raw).all():
        raise ValueError('Data must have 266 finite columns')
    X, labels = raw[:, :256], raw[:, 256:]
    if not np.isin(X, [0, 1]).all():
        raise ValueError('Pixel values must be binary')
    if not np.isin(labels, [0, 1]).all() or not np.all(labels.sum(axis=1) == 1):
        raise ValueError('Each label must be a valid one-hot vector')
    return X, np.argmax(labels, axis=1)


def stratified_split(y, test_size=0.3, seed=42):
    """最大余数法分配测试配额，再在每类内部随机采样。"""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    n_test = int(np.ceil(len(y)*test_size))
    if not 0 < test_size < 1 or np.any(counts < 2):
        raise ValueError('A valid split requires at least two samples in each class')
    ideal = counts * n_test / len(y)
    quota = np.floor(ideal).astype(int)
    remaining = n_test-int(quota.sum())
    order = np.argsort(-(ideal-quota), kind='stable')
    quota[order[:remaining]] += 1
    if np.any((quota <= 0) | (quota >= counts)):
        raise ValueError('The requested ratio leaves an empty class in a subset')
    rng = np.random.RandomState(seed)
    train, test = [], []
    for c, n in zip(classes, quota):
        ix = rng.permutation(np.flatnonzero(y == c))
        test.extend(ix[:n]); train.extend(ix[n:])
    return rng.permutation(train), rng.permutation(test)


def stratified_folds(y, n_splits=5, seed=43):
    """按类轮流分配验证折，使每条样本恰好被验证一次。"""
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    if np.any(counts < n_splits):
        raise ValueError('Each class must have at least n_splits records')
    rng = np.random.RandomState(seed)
    bins = [[] for _ in range(n_splits)]
    offset = 0
    for c in classes:
        ids = rng.permutation(np.flatnonzero(y == c))
        for j, index in enumerate(ids):
            bins[(offset+j) % n_splits].append(index)
        offset = (offset+len(ids)) % n_splits
    indices = np.arange(len(y))
    for b in bins:
        valid = np.sort(b)
        mask = np.ones(len(y), dtype=bool); mask[valid] = False
        yield indices[mask], valid


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        if not np.isfinite(var_smoothing) or var_smoothing <= 0:
            raise ValueError('var_smoothing must be positive')
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float); y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts/len(y)
        self.theta_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.raw_var_ = np.array([X[y == c].var(axis=0) for c in self.classes_])
        self.epsilon_ = self.var_smoothing * float(np.var(X, axis=0).max())
        self.epsilon_ = max(self.epsilon_, np.finfo(float).tiny)
        self.var_ = self.raw_var_+self.epsilon_
        return self

    def joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        scores=[]
        for prior, mean, var in zip(self.class_prior_,self.theta_,self.var_):
            scores.append(np.log(prior)-0.5*np.sum(np.log(2*np.pi*var)+(X-mean)**2/var,axis=1))
        return np.column_stack(scores)

    def predict_log_proba(self, X):
        joint=self.joint_log_likelihood(X)
        m=joint.max(axis=1, keepdims=True)
        return joint-m-np.log(np.exp(joint-m).sum(axis=1,keepdims=True))

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X),axis=1)]


class BernoulliNaiveBayes:
    """二值像素的补充对照模型，使用固定Laplace平滑alpha=1。"""
    def fit(self, X, y):
        self.classes_,counts=np.unique(y,return_counts=True)
        self.class_prior_=counts/len(y)
        self.feature_prob_=np.array([(X[y==c].sum(axis=0)+1)/(n+2) for c,n in zip(self.classes_,counts)])
        return self

    def joint_log_likelihood(self, X):
        p=self.feature_prob_
        return X@np.log(p).T+(1-X)@np.log(1-p).T+np.log(self.class_prior_)

    def predict_log_proba(self, X):
        joint=self.joint_log_likelihood(X);m=joint.max(axis=1,keepdims=True)
        return joint-m-np.log(np.exp(joint-m).sum(axis=1,keepdims=True))

    def predict_proba(self, X): return np.exp(self.predict_log_proba(X))
    def predict(self, X): return self.classes_[self.joint_log_likelihood(X).argmax(axis=1)]


def classification_metrics(y, pred, n_classes=10):
    C=np.zeros((n_classes,n_classes),dtype=int)
    np.add.at(C,(y,pred),1)
    tp=np.diag(C);support=C.sum(axis=1);predicted=C.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(n_classes),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(n_classes),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(n_classes),where=(precision+recall)>0)
    accuracy=float(tp.sum()/C.sum())
    summary={'accuracy':accuracy,'error_rate':1-accuracy,'correct':int(tp.sum()),'errors':int(C.sum()-tp.sum()),'n':int(C.sum()),'macro_precision':float(precision.mean()),'macro_recall':float(recall.mean()),'macro_f1':float(f1.mean()),'weighted_precision':float(np.average(precision,weights=support)),'weighted_recall':float(np.average(recall,weights=support)),'weighted_f1':float(np.average(f1,weights=support)),'micro_precision':accuracy,'micro_recall':accuracy,'micro_f1':accuracy}
    rows=[{'digit':c,'support':int(support[c]),'predicted':int(predicted[c]),'tp':int(tp[c]),'fp':int(predicted[c]-tp[c]),'fn':int(support[c]-tp[c]),'precision':float(precision[c]),'recall':float(recall[c]),'f1':float(f1[c])} for c in range(n_classes)]
    return summary,rows,C


def binary_roc(y, score):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    if len(y)!=len(score) or not np.isfinite(score).all():
        raise ValueError('ROC scores must be finite and match labels')
    P=y.sum();N=len(y)-P
    if P==0 or N==0:raise ValueError('ROC requires positive and negative samples')
    order=np.argsort(-score,kind='stable');a=score[order];b=y[order]
    ends=np.r_[np.flatnonzero(np.diff(a)),len(a)-1]
    tp=np.cumsum(b)[ends];fp=ends+1-tp
    tpr=np.r_[0.,tp/P];fpr=np.r_[0.,fp/N]
    threshold=np.r_[np.inf,a[ends]]
    auc=float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2))
    return fpr,tpr,threshold,auc


def multiclass_roc(y, log_proba):
    one_hot=(y[:,None]==np.arange(10)[None,:]).astype(int)
    curves=[]
    for c in range(10):curves.append(binary_roc(one_hot[:,c],log_proba[:,c]))
    micro=binary_roc(one_hot.ravel(),log_proba.ravel())
    aucs=np.array([x[3] for x in curves]);supports=one_hot.sum(axis=0)
    return curves,micro,{'macro_auc':float(aucs.mean()),'weighted_auc':float(np.average(aucs,weights=supports)),'micro_auc':micro[3],'class_auc':aucs.tolist()}


def select_smoothing(X, y):
    rows=[];folds=list(stratified_folds(y))
    for smoothing in SMOOTHING:
        for i,(tr,va) in enumerate(folds,1):
            model=GaussianNaiveBayes(smoothing).fit(X[tr],y[tr])
            pred=model.predict(X[va])
            rows.append({'var_smoothing':smoothing,'fold':i,'train_n':len(tr),'validation_n':len(va),'correct':int(np.sum(pred==y[va])),'accuracy':float(np.mean(pred==y[va]))})
    means=[np.mean([r['accuracy'] for r in rows if r['var_smoothing']==s]) for s in SMOOTHING]
    return SMOOTHING[int(np.argmax(means))],rows


def save_fig(fig, path):
    fig.savefig(path,dpi=200,bbox_inches='tight')
    plt.close(fig)


def plot_results(X,y,tr,te,pred,proba,classes,C,curves,micro,auc,cv,train_means,out):
    rng=np.random.RandomState(42);ids=rng.choice(len(X),6,replace=False)
    fig,axes=plt.subplots(2,3,figsize=(7.5,5))
    for ax,i in zip(axes.flat,ids):ax.imshow(X[i].reshape(16,16),cmap='gray',vmin=0,vmax=1);ax.set_title(f'行号{i}，数字{y[i]}');ax.axis('off')
    fig.tight_layout();save_fig(fig,out/'data_preview.png')
    fig,axes=plt.subplots(2,5,figsize=(10,4.3))
    for c,ax in enumerate(axes.flat):ax.imshow(train_means[c].reshape(16,16),cmap='gray',vmin=0,vmax=1);ax.set_title(f'类别{c}');ax.axis('off')
    fig.tight_layout();save_fig(fig,out/'class_mean_images.png')
    fig,ax=plt.subplots(figsize=(8,4))
    counts=np.bincount(y[tr],minlength=10);tests=np.bincount(y[te],minlength=10)
    ax.bar(np.arange(10),counts,label='训练集');ax.bar(np.arange(10),tests,bottom=counts,label='测试集')
    ax.set(xlabel='数字类别',ylabel='样本数',xticks=np.arange(10));ax.legend();fig.tight_layout();save_fig(fig,out/'split_distribution.png')
    means=[np.mean([r['accuracy'] for r in cv if r['var_smoothing']==s]) for s in SMOOTHING]
    std=[np.std([r['accuracy'] for r in cv if r['var_smoothing']==s],ddof=1) for s in SMOOTHING]
    fig,ax=plt.subplots(figsize=(7.5,4));ax.errorbar(SMOOTHING,means,yerr=std,fmt='o-',capsize=4);ax.set_xscale('log');ax.set(xlabel='方差平滑系数',ylabel='训练集内部五折验证准确率');ax.grid(alpha=.2);fig.tight_layout();save_fig(fig,out/'smoothing_cv.png')
    normalized=C/C.sum(axis=1,keepdims=True)
    fig,axes=plt.subplots(1,2,figsize=(12,5.2))
    for ax,Z,title in zip(axes,[C,normalized],['测试集混淆矩阵（计数）','按真实类别归一化']):
        im=ax.imshow(Z,cmap='Blues',vmin=0);fig.colorbar(im,ax=ax,shrink=.75)
        ax.set(title=title,xlabel='预测类别',ylabel='真实类别',xticks=np.arange(10),yticks=np.arange(10))
        for i in range(10):
            for j in range(10):
                label=str(C[i,j]) if title.endswith('（计数）') else f'{Z[i,j]:.2f}'
                ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if Z[i,j]>.6*Z.max() else 'black')
    fig.tight_layout();save_fig(fig,out/'confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(9,4));positions=np.arange(10)
    for offset,key,title in [(-.25,'precision','Precision'),(0,'recall','Recall'),(.25,'f1','F1')]:ax.bar(positions+offset,[r[key] for r in classes],width=.25,label=title)
    ax.set(xlabel='数字类别',ylabel='指标值',ylim=(0,1.08),xticks=positions);ax.legend(ncol=3);fig.tight_layout();save_fig(fig,out/'class_metrics.png')
    colors=plt.get_cmap('tab10').colors
    fig,ax=plt.subplots(figsize=(8,6.1))
    for c,curve in enumerate(curves):ax.plot(curve[0],curve[1],color=colors[c],linewidth=1.4,label=f'{c}: AUC={curve[3]:.4f}')
    ax.plot(micro[0],micro[1],color='black',linestyle='--',linewidth=2,label=f'micro: {micro[3]:.4f}')
    ax.plot([0,1],[0,1],':',color='gray');ax.set(xlabel='假正例率 FPR',ylabel='真正例率 TPR',xlim=(0,1),ylim=(0,1.01),title='测试集一对其余（OvR）ROC');ax.legend(loc='lower right',fontsize=9);ax.grid(alpha=.2);fig.tight_layout();save_fig(fig,out/'roc_all.png')
    fig,ax=plt.subplots(figsize=(7.5,5.3))
    for c,curve in enumerate(curves):ax.plot(curve[0],curve[1],color=colors[c],label=str(c))
    ax.set(xlabel='FPR',ylabel='TPR',xlim=(0,.2),ylim=(.5,1.005),title='ROC左上区域局部图');ax.legend(ncol=5,fontsize=9,loc='lower right');ax.grid(alpha=.2);fig.tight_layout();save_fig(fig,out/'roc_zoom.png')
    wrong=np.flatnonzero(pred!=y[te]);wrong=wrong[np.argsort(-proba[wrong].max(axis=1),kind='stable')][:12]
    fig,axes=plt.subplots(3,4,figsize=(10,7))
    for ax in axes.flat:ax.axis('off')
    for ax,i in zip(axes.flat,wrong):
        ax.imshow(X[te[i]].reshape(16,16),cmap='gray',vmin=0,vmax=1)
        ax.set_title(f'行{te[i]}：真实{y[te[i]]} → 预测{pred[i]}\n最大后验={proba[i].max():.3f}',fontsize=10)
    fig.tight_layout();save_fig(fig,out/'error_examples.png')


def run(data_path=None,output=None,seed=42):
    path=ROOT/'data/semeion.data' if data_path is None else Path(data_path)
    out=ROOT/'outputs' if output is None else Path(output);out.mkdir(parents=True,exist_ok=True)
    X,y=load_data(path);tr,te=stratified_split(y,seed=seed)
    best,cv=select_smoothing(X[tr],y[tr]);model=GaussianNaiveBayes(best).fit(X[tr],y[tr]);base=GaussianNaiveBayes(1e-9).fit(X[tr],y[tr]);bern=BernoulliNaiveBayes().fit(X[tr],y[tr])
    pred=model.predict(X[te]);lp=model.predict_log_proba(X[te]);prob=np.exp(lp)
    train,_,_=classification_metrics(y[tr],model.predict(X[tr]));metrics,rows,C=classification_metrics(y[te],pred)
    curves,micro,auc=multiclass_roc(y[te],lp)
    for c in range(10):rows[c]['auc']=auc['class_auc'][c]
    base_metrics,_,_=classification_metrics(y[te],base.predict(X[te]));bern_metrics,_,_=classification_metrics(y[te],bern.predict(X[te]));_,_,bern_auc=multiclass_roc(y[te],bern.predict_log_proba(X[te]))
    counts=np.bincount(y,minlength=10);trcounts=np.bincount(y[tr],minlength=10);tecounts=np.bincount(y[te],minlength=10)
    packed=np.packbits(X.astype(np.uint8),axis=1);unique,ct=np.unique(packed,axis=0,return_counts=True)
    train_keys={r.tobytes() for r in packed[tr]};cross=sum(r.tobytes() in train_keys for r in packed[te])
    wrong=np.flatnonzero(pred!=y[te]);confidence=prob.max(axis=1)
    errors=[{'test_position':int(i),'source_row':int(te[i]),'actual':int(y[te[i]]),'prediction':int(pred[i]),'confidence':float(confidence[i])} for i in wrong]
    pairs=sorted([{'actual':i,'prediction':j,'count':int(C[i,j])} for i in range(10) for j in range(10) if i!=j and C[i,j]],key=lambda r:(-r['count'],r['actual'],r['prediction']))
    result={'student':{'name':'尚文轩','id':'2412456','class':'0968','teacher':'孙国磊'},'data':{'n_samples':len(X),'n_features':X.shape[1],'label_count':10,'binary_pixels':True,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'class_counts':counts.tolist(),'duplicate_feature_rows':int(np.sum(ct-1)),'test_rows_matching_train_features':int(cross)},'protocol':{'split_method':'manual largest-remainder stratified sampling','seed':seed,'n_train':len(tr),'n_test':len(te),'train_class_counts':trcounts.tolist(),'test_class_counts':tecounts.tolist(),'cv_folds':5,'cv_seed':43,'smoothing_candidates':SMOOTHING,'selected_smoothing':best,'epsilon':model.epsilon_,'score_for_roc':'normalized log posterior, OvR','smoothing_chosen_on':'training folds only'},'training':train,'test':metrics,'auc':auc,'per_class':rows,'confusion_matrix':C.tolist(),'baseline_gaussian':base_metrics,'bernoulli_comparison':{**bern_metrics,**bern_auc},'diagnostics':{'raw_zero_class_feature_variances':int(np.sum(model.raw_var_==0)),'constant_training_features':int(np.sum(X[tr].var(axis=0)==0)),'nonfinite_log_posteriors':int(np.sum(~np.isfinite(lp))),'max_probability_sum_error':float(np.max(np.abs(prob.sum(axis=1)-1))),'wrong_with_confidence_above_095':int(np.sum(confidence[wrong]>.95)),'top_confusions':pairs[:8]},'versions':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__}}
    save_csv(out/'split_counts.csv',[{'digit':c,'total':int(counts[c]),'train':int(trcounts[c]),'test':int(tecounts[c]),'test_fraction':float(tecounts[c]/counts[c])} for c in range(10)])
    membership={int(j):'train' for j in tr};membership.update({int(j):'test' for j in te})
    save_csv(out/'split_indices.csv',[{'source_row':i,'digit':int(y[i]),'subset':membership[i]} for i in range(len(y))])
    save_csv(out/'cv_results.csv',cv);save_csv(out/'class_metrics.csv',rows)
    save_csv(out/'confusion_matrix.csv',[{'true_digit':i,**{f'pred_{j}':int(C[i,j]) for j in range(10)}} for i in range(10)])
    save_csv(out/'test_predictions.csv',[{'source_row':int(j),'actual':int(y[j]),'prediction':int(pred[i]),**{f'prob_{c}':float(prob[i,c]) for c in range(10)},**{f'log_prob_{c}':float(lp[i,c]) for c in range(10)}} for i,j in enumerate(te)])
    save_csv(out/'error_records.csv',errors)
    for c,(fpr,tpr,threshold,a) in enumerate(curves):save_csv(out/f'roc_digit_{c}.csv',[{'fpr':float(f),'tpr':float(t),'threshold':'inf' if np.isinf(h) else float(h)} for f,t,h in zip(fpr,tpr,threshold)])
    save_csv(out/'roc_micro.csv',[{'fpr':float(f),'tpr':float(t),'threshold':'inf' if np.isinf(h) else float(h)} for f,t,h in zip(*micro[:3])])
    np.savez_compressed(out/'gaussian_parameters.npz',classes=model.classes_,priors=model.class_prior_,means=model.theta_,variances=model.var_,raw_variances=model.raw_var_,epsilon=model.epsilon_,train_indices=tr,test_indices=te)
    plot_results(X,y,tr,te,pred,prob,rows,C,curves,micro,auc,cv,model.theta_,out)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['实验四：基于朴素贝叶斯的手写数字分类','姓名：尚文轩  学号：2412456  班号：0968  指导教师：孙国磊',f'数据：{len(X)}个样本，{X.shape[1]}个二值像素，10个类别',f'手写分层采样：训练{len(tr)}，测试{len(te)}，随机种子{seed}',f'训练集五折选择的方差平滑系数：{best:g}',f'测试集准确率：{metrics["accuracy"]:.6f} ({metrics["correct"]}/{metrics["n"]})',f'Macro Precision / Recall / F1: {metrics["macro_precision"]:.6f} / {metrics["macro_recall"]:.6f} / {metrics["macro_f1"]:.6f}',f'Macro / micro AUC: {auc["macro_auc"]:.6f} / {auc["micro_auc"]:.6f}','', '数字  支持数  Precision  Recall     F1        AUC']
    lines += [f'{r["digit"]:>2}    {r["support"]:>3}     {r["precision"]:.6f}  {r["recall"]:.6f}  {r["f1"]:.6f}  {r["auc"]:.6f}' for r in rows]
    lines+=['','混淆矩阵（行：真实类别；列：预测类别）',str(C),'',f'固定平滑1e-9高斯基线测试准确率：{base_metrics["accuracy"]:.6f}',f'Bernoulli补充对照准确率：{bern_metrics["accuracy"]:.6f}']
    text='\n'.join(lines);print(text,flush=True);(out/'console_results.txt').write_text(text,encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='实验四：手写分层采样与朴素贝叶斯分类')
    parser.add_argument('--data',type=Path,default=None)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();run(args.data,args.output,args.seed)
