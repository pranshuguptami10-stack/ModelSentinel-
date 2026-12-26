"""Binary classification metrics implemented in Python to keep monitoring available."""

def evaluate(y_true,y_pred,probability):
    if not (len(y_true)==len(y_pred)==len(probability)) or len(y_true)==0:
        raise ValueError("evaluation inputs must be non-empty and have equal lengths")
    truth=[int(x) for x in y_true]; pred=[int(x) for x in y_pred]; prob=[float(x) for x in probability]
    if any(x not in (0,1) for x in truth+pred): raise ValueError("binary metrics require labels encoded as 0 or 1")
    tp=sum(t==1 and p==1 for t,p in zip(truth,pred)); tn=sum(t==0 and p==0 for t,p in zip(truth,pred))
    fp=sum(t==0 and p==1 for t,p in zip(truth,pred)); fn=sum(t==1 and p==0 for t,p in zip(truth,pred))
    precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    positives=sum(truth); negatives=len(truth)-positives; roc_auc=None; pr_auc=None
    if positives and negatives:
        ordered=sorted(zip(prob,truth),key=lambda x:x[0]); rank_sum=0.0; i=0
        while i<len(ordered):
            j=i+1
            while j<len(ordered) and ordered[j][0]==ordered[i][0]: j+=1
            avg_rank=((i+1)+j)/2
            rank_sum+=avg_rank*sum(y for _,y in ordered[i:j]); i=j
        roc_auc=(rank_sum-positives*(positives+1)/2)/(positives*negatives)
        ordered=sorted(zip(prob,truth),key=lambda x:x[0],reverse=True); tp_seen=fp_seen=0; ap=0.0; i=0
        while i<len(ordered):
            j=i+1
            while j<len(ordered) and ordered[j][0]==ordered[i][0]: j+=1
            group_pos=sum(y for _,y in ordered[i:j]); group_neg=(j-i)-group_pos
            tp_seen+=group_pos; fp_seen+=group_neg
            if group_pos: ap+=(group_pos/positives)*(tp_seen/(tp_seen+fp_seen))
            i=j
        pr_auc=ap
    return {"accuracy":(tp+tn)/len(truth),"precision":precision,"recall":recall,"f1":f1,"roc_auc":roc_auc,"pr_auc":pr_auc,"confusion_matrix":[[tn,fp],[fn,tp]],"positive_rate":sum(pred)/len(pred)}
