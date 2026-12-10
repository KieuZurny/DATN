"""Classification summaries for the same evaluated frames and channel subsets."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score


def classification_metrics(targets, predictions, snrs, channels, classes):
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    snrs, channels = np.asarray(snrs), np.asarray(channels)
    def summary(mask):
        y, pred = targets[mask], predictions[mask]
        labels = list(range(len(classes)))
        cm = confusion_matrix(y, pred, labels=labels)
        p, r, f, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        norm = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(1, keepdims=True)!=0)
        return {'accuracy':float(np.mean(y==pred)), 'macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),
            'class_names':classes, 'confusion_matrix':cm.tolist(), 'confusion_matrix_raw':cm.tolist(), 'confusion_matrix_norm':norm.tolist(),
            'per_class':{name:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(support[i])} for i,name in enumerate(classes)},
            'per_snr':{str(float(v)):{'accuracy':float(np.mean(predictions[mask & (snrs==v)]==targets[mask & (snrs==v)])),
                'count':int(np.sum(mask & (snrs==v)))} for v in np.unique(snrs[mask])}}
    result = summary(np.ones(len(targets),dtype=bool))
    result['per_channel_metrics']={str(ch):summary(channels==ch) for ch in np.unique(channels)}
    return result
