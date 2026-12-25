import numpy as np
import torch


class ShowSegmentResult:

    def __init__(self, num_classes=21, num_bg_classes=1, ignore_labels=None):
        """
        Args:
            num_classes: float, class number with background
        """
        if ignore_labels is None:
            ignore_labels = [255]
        self.ignore_labels = ignore_labels
        self.num_classes = num_classes
        self.num_bg_classes = num_bg_classes
        self.hist = np.zeros((num_classes, num_classes))
        self.result = None

    @staticmethod
    def _fast_hist(label_true, label_pred, num_classes, num_bg_classes=None):
        """
        Args:
            label_true: size-->[h*w] the true class label map flatted with background
            label_pred: size-->[h*w] the predicted class label map flatted with background
            num_classes: float class number with background

        Returns: confusion matrix of segment in pixel
        """
        if num_bg_classes:
            label_true = np.clip(label_true, 0, num_classes + num_bg_classes - 1)
            label_pred = np.clip(label_pred, 0, num_classes + num_bg_classes - 1)

        mask = (label_true >= 0) & (label_true < num_classes)
        hist = np.bincount(
            num_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=num_classes ** 2,
        )
        return hist.reshape(num_classes, num_classes)

    def add_prediction(self, label_true, label_pred):
        """
        Args:
            label_true: numpy size-->[h, w] the true class label map with background
            label_pred: numpy size-->[h, w] the predicted class label map with background

        Returns: a dict like {"pAcc": acc, "mAcc": acc_cls, "mIoU": mean_iu, "IoU": cls_iu}
        """

        # Create a mask to ignore labels 255 and 0
        ignore_mask = ~(np.isin(label_true, self.ignore_labels))

        # Apply the mask and flatten the arrays
        label_true_flat = label_true[ignore_mask].flatten()
        label_pred_flat = label_pred[ignore_mask].flatten()

        self.hist += self._fast_hist(label_true_flat, label_pred_flat, self.num_classes, self.num_bg_classes)

    def calculate(self):
        diag = np.diag(self.hist)
        with np.errstate(divide="ignore", invalid="ignore"):
            acc = diag.sum() / self.hist.sum()
            _acc_cls = diag / self.hist.sum(axis=1)
            acc_cls = np.nanmean(_acc_cls)
            iu = diag / (self.hist.sum(axis=1) + self.hist.sum(axis=0) - diag)
            valid = self.hist.sum(axis=1) > 0
            mean_iu = np.nanmean(iu[valid])
        cls_iu = dict(zip(range(self.num_classes), iu))

        self.result = {"pAcc": acc, "mAcc": acc_cls, "mIoU": mean_iu, "IoU": cls_iu}

        return self.result

    def clear_prediction(self):
        self.hist = np.zeros((self.num_classes, self.num_classes))
        self.result = None


def cam_to_label(cam, cls_label, bkg_thre=0.6, cls_thre=0.7, is_normalize=True):
    """
    Args:
        is_normalize:
        cam: size-->[bs, n_cls, h, w] without the background
        cls_label: size-->[bs, n_cls] identify the class id of this picture without background
        bkg_thre: float, identify the min thresh of a class cam [0-1]
        cls_thre: float, identify the classification thresh [0-1]
    Returns:
        _pseudo_label: size-->[bs, h, w] the class label map with background
    """
    b, c, h, w = cam.shape

    cls_label_rep = (cls_label > cls_thre).unsqueeze(-1).unsqueeze(-1).repeat([1, 1, h, w])
    reshape_cam = cam.reshape(b, c, -1)
    if is_normalize:
        reshape_cam -= reshape_cam.amin(dim=-1, keepdim=True)
        reshape_cam /= reshape_cam.amax(dim=-1, keepdim=True) + 1e-6
    if bkg_thre > 0:
        reshape_cam[reshape_cam < bkg_thre] = 0
        reshape_cam = reshape_cam.reshape(b, c, h, w)

        valid_cam = cls_label_rep * reshape_cam
        cam_value, _pseudo_label = valid_cam.max(dim=1, keepdim=False)
        _pseudo_label += 1
        _pseudo_label[cam_value == 0] = 0
    else:
        reshape_cam = reshape_cam.reshape(b, c, h, w)
        valid_cam = cls_label_rep * reshape_cam
        valid_cam = torch.cat([torch.pow(1 - valid_cam.amax(dim=1, keepdim=True), 2), valid_cam], dim=1)
        _pseudo_label = valid_cam.argmax(dim=1)
    return valid_cam, _pseudo_label



def cam_to_label_minimal(cam, cls=None, bkg_thre=0.3, cls_thre=0.5, is_normalize=True):
    """
    Args:
        cam: Tensor [B, n_cls, H, W]  已包含背景通道（如有需要请提前 cat）
        bkg_thre: 若 >0，低于该值的像素标为背景；否则直接 argmax
        is_normalize: 是否把每张 CAM 归一到 [0,1]
    Returns:
        valid_cam: Tensor [B, n_cls, H, W]  归一化后的 CAM
        pseudo_label: Tensor [B, H, W]  像素级标签，0 为背景，1..n_cls 为前景
    """
    b, c, h, w = cam.shape
    cam = cam.clone()

    # 归一化
    if is_normalize:
        cam = cam.view(b, c, -1)  # [B, C, L]
        cam -= cam.amin(dim=-1, keepdim=True)
        cam /= (cam.amax(dim=-1, keepdim=True) + 1e-6)
        cam = cam.view(b, c, h, w)

    if cls is not None:
        cls_presence = (cls > cls_thre).float()
        cls_presence_rep = cls_presence.unsqueeze(-1).unsqueeze(-1).repeat([1, 1, h, w])
        cam = cam * cls_presence_rep

    if bkg_thre > 0:
        cam[cam < bkg_thre] = 0

    # 背景通道放第 0 位
    bg_score = torch.pow(1 - cam.amax(dim=1, keepdim=True), 2)
    valid_cam = torch.cat([bg_score, cam], dim=1)   # [B, n_cls+1, H, W]

    # 直接 argmax 得到标签
    pseudo_label = valid_cam.argmax(dim=1)          # [B, H, W]

    return valid_cam, pseudo_label
