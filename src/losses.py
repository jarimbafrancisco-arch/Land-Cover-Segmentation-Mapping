import torch
import torch.nn.functional as F

def weighted_cross_entropy(logits, targets, class_weights):

    return F.cross_entropy(
        logits,
        targets,
        weight=class_weights,
        ignore_index=255
    )

def soft_dice_loss(logits, targets, smooth=1e-6):
    probabilities = torch.softmax(logits.float(), dim=1)
    valid_mask = targets != 255
    safe_targets = targets.clone()
    safe_targets[~valid_mask] = 0
    one_hot = F.one_hot(
        safe_targets,
        num_classes=logits.shape[1]
    )

    one_hot = one_hot.permute(0, 3, 1, 2).float()
    valid_mask = valid_mask.unsqueeze(1)
    probabilities = probabilities * valid_mask
    one_hot = one_hot * valid_mask
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = (
        probabilities.sum(dim=(0, 2, 3))
        + one_hot.sum(dim=(0, 2, 3))
    )
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return 1 - dice.mean()  

def combined_loss(logits, targets, class_weights, dice_weight=0.5):

        ce_loss = weighted_cross_entropy(
            logits, targets, class_weights
        )

        dice_loss = soft_dice_loss(logits, targets)

        return (1 - dice_weight) * ce_loss + dice_weight * dice_loss

def segmentation_loss(logits, targets, class_weights,
                      loss_type="wce", dice_weight=0.5):

    if loss_type == "wce":
        return weighted_cross_entropy(
            logits, targets, class_weights
        )

    elif loss_type == "wce_dice":
        return combined_loss(
            logits, targets, class_weights, dice_weight
        )

    else:
        raise ValueError(f"Unknown loss: {loss_type}")