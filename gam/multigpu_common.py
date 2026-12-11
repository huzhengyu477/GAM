"""V11 execution helpers; the V9 model, labels and scorer are reused unchanged."""
import torch
from vtg.evaluation import move_model_inputs


def criterion_output(model, criterion, batch, device):
    out = model(**move_model_inputs(batch, device))
    return criterion(out.intervals, out.presence_logits,
        [t.to(device, non_blocking=True) for t in batch['targets']],
        annotation_scopes=batch['annotation_scope'],
        membership_logits=out.membership_logits, start_logits=out.start_logits,
        end_logits=out.end_logits, pred_start_idx=out.pred_start_idx,
        pred_end_idx=out.pred_end_idx, temporal_valid_lengths=out.temporal_valid_lengths,
        temporal_mask=out.temporal_mask)


def weighted_loss(loss, batch, logical_samples, logical_positives):
    # V9 averages localization over positive samples and presence over all samples.
    # Separate denominators preserve that objective when splitting a logical batch.
    positive = sum(int(t.numel() > 0) for t in batch['targets'])
    return ((loss.start_contrib + loss.end_contrib + loss.membership_contrib)
            * positive / max(logical_positives, 1)
            + loss.presence_contrib * len(batch['targets']) / max(logical_samples, 1))
