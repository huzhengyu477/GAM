"""GT-blind reranking and competition on original integer-frame slot endpoints."""
import numpy as np
from vendor.frame_grid import frame_nms

def prepare(slots,T):
 spans=np.array([[s['start_idx'],s['end_idx']] for s in slots],dtype=np.int64)
 scores=np.array([s['score'] for s in slots],dtype=np.float64)
 assert len(spans)>0 and T>0 and np.isfinite(scores).all()
 assert np.all(scores[:-1]>=scores[1:])
 assert np.all((0<=spans[:,0])&(spans[:,0]<=spans[:,1])&(spans[:,1]<T))
 length=spans[:,1]-spans[:,0]+1
 inter=np.maximum(0,np.minimum(spans[:,None,1],spans[None,:,1])-np.maximum(spans[:,None,0],spans[None,:,0])+1)
 iou=inter/(length[:,None]+length[None,:]-inter)
 iomin=inter/np.minimum(length[:,None],length[None,:])
 selected=np.flatnonzero(scores>=.2)
 ranked=np.array(frame_nms(spans,scores,.5,max_keep=10),dtype=np.int64)
 committed=selected[frame_nms(spans[selected],scores[selected],.5,max_keep=10)] if len(selected) else selected
 return dict(spans=spans,scores=scores,iou=iou,iomin=iomin,ranked=ranked,committed=committed,selected=selected,cache={})

def vote_scores(p,m):
 if m['alpha']==0:return p['scores']
 key=(m['tau'],m['supporters'],m['alpha'])
 if key in p['cache']:return p['cache'][key]
 support=p['iou']**2*p['scores'][None,:]
 support[(p['iou']<=m['tau'])|(p['scores'][None,:]<.2)]=0.
 np.fill_diagonal(support,0.)
 best=np.sort(support,axis=1)[:,-m['supporters']:][:,::-1]
 bonus=np.minimum(.3,m['alpha']*(best*np.array([1.,.5])[:m['supporters']]).sum(1))
 result=p['scores']+bonus
 p['cache'][key]=result
 return result

def ordered(ids,score):
 return np.asarray(ids,dtype=np.int64)[np.argsort(-score[ids],kind='stable')]

def suppress(p,ids,score,mode):
 remaining=ordered(ids,score).tolist();kept=[]
 tau=.3 if mode=='nms30' else .5
 while remaining and len(kept)<10:
  i=remaining.pop(0);kept.append(i)
  remaining=[j for j in remaining if not (p['iou'][i,j]>tau or (mode=='iomin80' and p['iomin'][i,j]>.8))]
 return np.array(kept,dtype=np.int64)

def decode(p,m):
 mode=m['mode'];score=vote_scores(p,m)
 if mode=='baseline':
  top=0;committed=p['committed'];ranked=p['ranked']
 elif mode=='rerank_fixed':
  ranked=ordered(p['ranked'],score);top=int(ranked[0]);committed=p['committed']
 else:
  ranked=suppress(p,np.arange(len(score)),score,mode)
  committed=suppress(p,p['selected'],score,mode);top=int(ranked[0])
 return dict(top1_idx=top,committed_idx=committed,ranked_idx=ranked,top1=p['spans'][top].tolist(),
             committed=p['spans'][committed].tolist(),candidates=p['spans'][ranked].tolist(),ranking_scores=score)
