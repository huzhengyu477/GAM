"""Split a logical batch over two ranks without changing padding or denominators."""
import math
import torch.nn.functional as F


class PairedLogicalCollator:
    def __init__(self, collator, part):
        if part not in (0,1):raise ValueError('A logical batch is shared by exactly two ranks')
        self.collator=collator
        self.part=part

    def reader_stats(self):
        return self.collator.reader_stats()

    def __call__(self, examples):
        n=len(examples)
        if not n:raise ValueError('Use an explicit zero-weight dummy for an inactive logical group')
        split=math.ceil(n/2)
        selected=examples[self.part*split:(self.part+1)*split]
        real_n=len(selected)
        if not selected:selected=examples[:1]
        width=max(x['input_ids'].numel() for x in examples)
        padded=[]
        for item in selected:
            item=dict(item)
            missing=width-item['input_ids'].numel()
            for key,value in (('input_ids',self.collator.pad_token_id),('attention_mask',0),('moment_mask',False)):
                item[key]=F.pad(item[key],(missing,0),value=value)
            padded.append(item)
        # Read only this rank's visual objects. Full-batch text/video padding is
        # derived from cheap descriptors, so no duplicate full feature load is needed.
        batch=self.collator(padded)
        batch['spatial_pad_steps']=max(x['cache_locator']['T'] for x in examples)
        batch['spatial_pad_tokens']=max(x['cache_locator']['T']*x['cache_locator']['S'] for x in examples)
        batch['_logical_samples']=n
        batch['_logical_positives']=sum(x['targets'].numel()>0 for x in examples)
        batch['_rank_examples']=real_n
        return batch
