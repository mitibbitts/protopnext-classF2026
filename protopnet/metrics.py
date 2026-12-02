# ====== MODEL AND DATA LOADING ======
from typing import List

import torch
import torch.utils.data
import torchvision.transforms as transforms
from torchmetrics import Metric


# ======== HELPER FUNCTIONS ========
def in_bbox(loc, bbox):
    return (
        loc[0] >= bbox[0]
        and loc[0] <= bbox[1]
        and loc[1] >= bbox[2]
        and loc[1] <= bbox[3]
    )


def add_gaussian_noise(
    norm_img,
    generator,
    std=0.2,
    eps=0.25,
    protected_boxes=None,
):
    """
    Adds noise to an image tensor, with constraints on the noise's magnitude.

    Parameters:
    - norm_img (torch.Tensor): Normalized image tensor.
    - std (float): Standard deviation of the Gaussian noise.
    - eps (float): Maximum absolute value of the noise elements.
    - generator (torch.Generator): Generator for random numbers, specifying device.
    - protected_boxes (list of tuples): Optional list of bounding boxes to protect from noise (specifically for use in spatial alignment). Each box is defined as (top, left, bottom, right).

    Returns:
    - torch.Tensor: Perturbed image.
    """
    # Create Gaussian noise with the specified standard deviation using the provided generator
    noise = torch.zeros(norm_img.shape, device=norm_img.device).normal_(
        mean=0, std=std, generator=generator
    )
    # Constrain the noise to be within the specified epsilon limits
    noise = torch.clamp(noise, min=-eps, max=eps)
    if protected_boxes:
        for batch_idx, (top, left, bottom, right) in enumerate(protected_boxes):
            noise[
                batch_idx,
                :,
                max(0, int(top)) : min(norm_img.shape[-2], int(bottom)),
                max(0, int(left)) : min(norm_img.shape[-1], int(right)),
            ] = 0
    # Add the constrained noise to the original image
    perturbed_img = norm_img + noise
    return perturbed_img


def add_random_mask(norm_img, generator, fraction=0.25, protected_boxes=None):
    """
    Zero a random contiguous rectangle in each image.

    Parameters:
    - norm_img (torch.Tensor): Normalized image tensor of shape [batch, channels, height, width].
    - generator (torch.Generator): Generator for random numbers, specifying device.
    - fraction (float): Fraction of the image area to be masked (between 0 and 1).
    - protected_boxes (list of tuples): Optional list of bounding boxes to protect from masking.
    Each box is defined as (top, left, bottom, right).

    Returns:
    - torch.Tensor: Image tensor with random masks applied.
    """
    if norm_img.ndim != 4:
        raise ValueError("norm_img must have shape [batch, channels, height, width].")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")

    batch_size, _, height, width = norm_img.shape
    side_scale = fraction**0.5
    mask_height = min(height, max(1, round(height * side_scale)))
    mask_width = min(width, max(1, round(width * side_scale)))
    max_top = height - mask_height
    max_left = width - mask_width

    protected_boxes = protected_boxes or []
    masked_img = norm_img.clone()
    for batch_idx in range(batch_size):
        protected_box = (
            protected_boxes[batch_idx]
            if batch_idx < len(protected_boxes)
            else None
        )
        for _ in range(100):
            top = (
                torch.randint(
                    max_top + 1,
                    (),
                    device=norm_img.device,
                    generator=generator,
                )
                if max_top
                else 0
            )
            left = (
                torch.randint(
                    max_left + 1,
                    (),
                    device=norm_img.device,
                    generator=generator,
                )
                if max_left
                else 0
            )
            top, left = int(top), int(left)
            bottom, right = top + mask_height, left + mask_width
            if protected_box is None:
                break
            prot_top, prot_left, prot_bottom, prot_right = protected_box
            overlaps = not (
                bottom <= prot_top
                or top >= prot_bottom
                or right <= prot_left
                or left >= prot_right
            )
            if not overlaps:
                break
        else:
            continue
        masked_img[
            batch_idx,
            :,
            top : bottom,
            left : right,
        ] = 0
    return masked_img


# ============ METRICS ============
class InterpMetrics(Metric):
    def __init__(
        self,
        num_classes,
        part_num,
        proto_per_class,
        img_sz=224,
        half_size=36,
        dist_sync_on_step=False,
        uncropped=True,
    ):
        """
        Base class for PartStabilityScore and PartConsistencyScore

        Parameters:
        - num_classes (int): The number of classes in the dataset.
        - part_num (int): The number of distinct parts in the dataset.
        - proto_per_class (int): The number of prototypes per class.
        - img_sz (int): Input image size to the network, default 224.
        - half_size (int): half of size of the prototype bounding box, defaults to 36.
        - dist_sync_on_step (bool): torchmetrics parameter.
        """
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.num_classes = num_classes
        self.half_size = half_size
        self.proto_per_class = proto_per_class
        self.img_sz = img_sz
        self.part_num = part_num
        self.uncropped = uncropped

    def filter_proto_acts(self, proto_acts, targets):
        """
        Select correct prototype activations according to ground truth labels
        output shape is batch_size, prototypes_per_class, feature_size, feature_size
        """
        feature_size = proto_acts.shape[-1]
        proto_acts_reshaped = proto_acts.view(
            proto_acts.shape[0],
            self.num_classes,
            self.proto_per_class,
            feature_size,
            feature_size,
        )
        proto_acts_selected = proto_acts_reshaped[
            torch.arange(proto_acts_reshaped.size(0)), targets
        ]
        return proto_acts_selected, targets

    def proto2part_and_masks(
        self,
        all_proto_acts,
        all_targets,
        all_sample_parts_centroids,
        all_sample_bounding_box,
    ):
        all_proto_acts = torch.cat(all_proto_acts, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_sample_bounding_box = torch.cat(all_sample_bounding_box, dim=0)

        # Enumerate all the classes, thus enumerate all the prototypes
        all_proto_to_part, all_proto_part_mask = [], []
        # `all_proto_to_part` each element indicates the corresponding object parts of a prototype on the images.
        # `all_proto_part_mask`each element indicates the existing (non-masked) object parts on the images of a prototype.
        for test_image_label in range(self.num_classes):
            arr_ids = torch.argwhere(all_targets == test_image_label).flatten().tolist()
            if len(arr_ids) == 0:
                continue
            class_proto_acts = all_proto_acts[arr_ids]
            selected_parts_centroids = [all_sample_parts_centroids[i] for i in arr_ids]
            selected_bboxes = all_sample_bounding_box[arr_ids]

            # Get part annotations on all the images of current class
            class_part_labels, class_part_masks = [], []
            """
            `class_part_labels` save the part labels of images in this class.
            `class_part_masks` save the part masks of images in this class.
            """
            for idx in range(len(class_proto_acts)):
                # Get part annotations
                part_labels, part_mask = [], torch.zeros((self.part_num,))
                bbox = selected_bboxes[idx]
                bbox_x1, bbox_y1, bbox_x2, bbox_y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                parts_centroids = selected_parts_centroids[idx]
                for part_centroid in parts_centroids:
                    part_id = int(
                        (part_centroid[0] - 1).item()
                    )  # The id of current object part (begin from 0)
                    part_mask[
                        part_id
                    ] = 1  # The current object part exists in current image
                    if self.uncropped:
                        part_labels.append(
                            [
                                part_id,
                                int(part_centroid[1] * self.img_sz),
                                int(part_centroid[2] * self.img_sz),
                            ]
                        )
                    else:
                        centroid_x, centroid_y = (
                            part_centroid[1] - bbox_x1,
                            part_centroid[2] - bbox_y1,
                        )
                        ratio_x, ratio_y = centroid_x / (
                            bbox_x2 - bbox_x1
                        ), centroid_y / (
                            bbox_y2 - bbox_y1
                        )  # Fit the bounding boxes' coordinates to the cropped images
                        re_centroid_x, re_centroid_y = int(self.img_sz * ratio_x), int(
                            self.img_sz * ratio_y
                        )
                        part_labels.append([part_id, re_centroid_x, re_centroid_y])

                class_part_labels.append(part_labels)
                class_part_masks.append(part_mask)

            for proto_idx in range(self.proto_per_class):
                img_num = len(class_proto_acts)
                proto_to_part = torch.zeros(
                    (img_num, self.part_num)
                )  # Element = 1 -> the prototype corresponds to this object part on this image, element = 0 otherwise
                for img_idx in range(img_num):
                    part_labels = class_part_labels[
                        img_idx
                    ]  # Get the part labels of current image
                    activation_map = class_proto_acts[
                        img_idx, proto_idx
                    ]  # Get the activation map of current prototype on current image
                    activation_map = activation_map.unsqueeze(0).unsqueeze(0)
                    upsampled_activation_map = (
                        transforms.Resize(
                            size=(self.img_sz, self.img_sz),
                            interpolation=transforms.InterpolationMode.BICUBIC,
                        )(activation_map)
                        .squeeze(0)
                        .squeeze(0)
                    )

                    max_value = upsampled_activation_map.max()
                    max_indices = (upsampled_activation_map == max_value).nonzero(
                        as_tuple=True
                    )

                    # to deal with a very unlikely (unless artificial) special case
                    # where max is not unique
                    if len(max_indices[0]) > 1 and len(max_indices[1]) > 1:
                        max_indices = (max_indices[0][:1], max_indices[0][:1])

                    region_pred = (
                        max(0, max_indices[0] - self.half_size),
                        min(self.img_sz, max_indices[0] + self.half_size),
                        max(0, max_indices[1] - self.half_size),
                        min(self.img_sz, max_indices[1] + self.half_size),
                    )  # Get the corresponding region of current prototype, (y1, y2, x1, x2)
                    # Get the corresponding object parts of current prototype
                    for part_label in part_labels:
                        part_id, centroid_x_gt, centroid_y_gt = (
                            part_label[0],
                            part_label[1],
                            part_label[2],
                        )
                        if in_bbox((centroid_y_gt, centroid_x_gt), region_pred):
                            proto_to_part[img_idx, part_id] = 1

                # class_part_masks = torch.stack(class_part_masks)
                all_proto_to_part.append(proto_to_part)
                all_proto_part_mask.append(class_part_masks)

        all_proto_part_mask = [torch.stack(o) for o in all_proto_part_mask]
        return all_proto_to_part, all_proto_part_mask


class PartConsistencyScore(InterpMetrics):
    def __init__(
        self,
        num_classes,
        part_num,
        proto_per_class,
        img_sz=224,
        half_size=36,
        part_thresh=0.8,
        dist_sync_on_step=False,
        uncropped=True,
    ):
        super().__init__(
            num_classes=num_classes,
            part_num=part_num,
            proto_per_class=proto_per_class,
            img_sz=img_sz,
            half_size=half_size,
            dist_sync_on_step=dist_sync_on_step,
            uncropped=uncropped,
        )
        self.part_thresh = part_thresh
        self.add_state("all_proto_acts", default=[], dist_reduce_fx="cat")
        self.add_state("all_targets", default=[], dist_reduce_fx="cat")
        self.add_state("all_sample_parts_centroids", default=[], dist_reduce_fx="cat")
        self.add_state("all_sample_bounding_box", default=[], dist_reduce_fx="cat")

    def update(self, proto_acts, targets, sample_parts_centroids, sample_bounding_box):
        batch_proto_acts, batch_targets = self.filter_proto_acts(proto_acts, targets)
        self.all_proto_acts.append(batch_proto_acts)
        self.all_targets.append(batch_targets)
        self.all_sample_parts_centroids.extend(sample_parts_centroids)
        self.all_sample_bounding_box.append(sample_bounding_box)

    def compute(self):
        all_proto_to_part, all_proto_part_mask = self.proto2part_and_masks(
            self.all_proto_acts,
            self.all_targets,
            self.all_sample_parts_centroids,
            self.all_sample_bounding_box,
        )
        all_proto_consis = []
        # Enumerate all the prototypes to calculate consistency score
        for proto_idx in range(len(all_proto_to_part)):
            proto_to_part = all_proto_to_part[proto_idx]
            proto_part_mask = all_proto_part_mask[proto_idx]
            assert (
                (1.0 - proto_part_mask) * proto_to_part
            ).sum() == 0  # Assert that the prototype does not correspond to an object part that cannot be visualized (not in the part annotations)
            proto_to_part_sum = proto_to_part.sum(axis=0)
            proto_part_mask_sum = proto_part_mask.sum(axis=0)
            proto_part_mask_sum = torch.where(
                proto_part_mask_sum == 0, proto_part_mask_sum + 1, proto_part_mask_sum
            )  # Eliminate the 0 elements in all_part_mask_sum~(prevent 0 from being denominator), it doesn't affect the evaluation result
            mean_part_float = proto_to_part_sum / proto_part_mask_sum
            mean_part = (
                mean_part_float >= self.part_thresh
            ).float()  # The prototope is determined to be non-consistent if  no element in the averaged corresponding object parts exceeds `part_thresh`

            if mean_part.sum() == 0:
                all_proto_consis.append(0.0)
            else:
                all_proto_consis.append(1.0)

        all_proto_consis = torch.tensor(all_proto_consis).float()
        consistency_score = all_proto_consis.mean()

        return consistency_score


class PartStabilityScore(InterpMetrics):
    def __init__(
        self,
        num_classes,
        part_num,
        proto_per_class,
        img_sz=224,
        half_size=36,
        dist_sync_on_step=False,
        uncropped=True,
    ):
        super().__init__(
            num_classes=num_classes,
            part_num=part_num,
            proto_per_class=proto_per_class,
            img_sz=img_sz,
            half_size=half_size,
            dist_sync_on_step=dist_sync_on_step,
            uncropped=uncropped,
        )

        self.add_state("all_proto_acts", default=[], dist_reduce_fx="cat")
        self.add_state("all_proto_acts_noisy", default=[], dist_reduce_fx="cat")
        self.add_state("all_targets", default=[], dist_reduce_fx="cat")
        self.add_state("all_sample_parts_centroids", default=[], dist_reduce_fx="cat")
        self.add_state("all_sample_bounding_box", default=[], dist_reduce_fx="cat")

    def update(
        self,
        proto_acts,
        proto_acts_noisy,
        targets,
        sample_parts_centroids,
        sample_bounding_box,
    ):
        batch_proto_acts, batch_targets = self.filter_proto_acts(proto_acts, targets)
        self.all_proto_acts.append(batch_proto_acts)
        self.all_targets.append(batch_targets)
        self.all_sample_parts_centroids.extend(sample_parts_centroids)
        self.all_sample_bounding_box.append(sample_bounding_box)

        batch_proto_acts_noisy, _ = self.filter_proto_acts(proto_acts_noisy, targets)
        self.all_proto_acts_noisy.append(batch_proto_acts_noisy)

    def compute(self):
        all_proto_to_part, _ = self.proto2part_and_masks(
            self.all_proto_acts,
            self.all_targets,
            self.all_sample_parts_centroids,
            self.all_sample_bounding_box,
        )
        all_proto_to_part_noisy, _ = self.proto2part_and_masks(
            self.all_proto_acts_noisy,
            self.all_targets,
            self.all_sample_parts_centroids,
            self.all_sample_bounding_box,
        )

        all_proto_stability = []
        for proto_idx in range(len(all_proto_to_part)):
            proto_to_part = all_proto_to_part[proto_idx]
            proto_to_part_noise = all_proto_to_part_noisy[proto_idx]
            # Determine whether the elements in `proto_to_part` and `proto_to_part_perturb` are equal
            difference_sum = torch.abs(proto_to_part - proto_to_part_noise).sum(dim=-1)
            is_equal = difference_sum == 0
            is_equal = is_equal.float()
            proto_stability = (
                is_equal.mean()
            )  # The ratio of elements that keep unchanged under perturbation
            all_proto_stability.append(proto_stability)

        all_proto_stability = torch.tensor(all_proto_stability).float()
        stability_score = all_proto_stability.mean()

        return stability_score


# --------------------------
# SPATIAL MISALIGNMENT ZONE
# --------------------------


class SpatialMisalignmentScore(Metric):
    """
    Measure prototype activation, rank, or location change after an attack.

    The three modes correspond to the metrics used by the spatial alignment
    benchmark: PAC, PRC, and PLC respectively.

    Based on Sacha et al. (2024)
    """

    full_state_update = False

    def __init__(self, mode: str, img_size: int = 224):
        super().__init__()
        mode = mode.lower()
        if mode not in {"pac", "prc", "plc"}:
            raise ValueError(f"Unknown spatial misalignment mode: {mode}, must be one of: 'pac', 'prc', 'plc'")
        self.mode = mode
        self.img_size = img_size
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        proto_acts: torch.Tensor,
        proto_acts_modified: torch.Tensor,
        targets: torch.Tensor,
        prototype_class_identity: torch.Tensor,
    ):
        if proto_acts.shape != proto_acts_modified.shape:
            raise ValueError(
                "Original and modified activations must have the same shape."
            )
        if proto_acts.ndim != 4:
            raise ValueError(
                "Prototype activations must have shape "
                "[batch, prototypes, height, width]."
            )
        if targets.ndim != 1 or targets.shape[0] != proto_acts.shape[0]:
            raise ValueError("Targets must have one class label per sample.")

        class_identity = prototype_class_identity.to(proto_acts.device)
        if class_identity.ndim == 2:
            if class_identity.shape[0] != proto_acts.shape[1]:
                raise ValueError(
                    "Prototype class identity has an invalid prototype dimension."
                )
            prototype_classes = class_identity.argmax(dim=1)
        elif (
            class_identity.ndim == 1 and class_identity.shape[0] == proto_acts.shape[1]
        ):
            prototype_classes = class_identity
        else:
            raise ValueError(
                "Prototype class identity must have shape "
                "[prototypes, classes] or [prototypes]."
            )

        batch_scores = []
        for sample_idx, target in enumerate(targets):
            target_prototypes = torch.where(prototype_classes == target)[0]
            if target_prototypes.numel() == 0:
                raise ValueError(f"No prototypes found for target class {int(target)}.")

            before = proto_acts[sample_idx].flatten(start_dim=1).amax(dim=1)
            after = proto_acts_modified[sample_idx].flatten(start_dim=1).amax(dim=1)
            top_target_offset = before[target_prototypes].argmax()
            top_target = target_prototypes[top_target_offset]

            if self.mode == "pac":
                before_top = before[top_target]
                after_top = after[top_target]
                if before_top == 0:
                    score = torch.where(
                        after_top == 0, before_top, before_top.new_tensor(100.0)
                    )
                else:
                    score = (1 - after_top / before_top) * 100
            elif self.mode == "prc":
                non_target = prototype_classes != target
                score = (
                    (after[non_target] > after[top_target]).sum()
                    - (before[non_target] > before[top_target]).sum()
                ).float()
            else:
                before_map = torch.nn.functional.interpolate(
                    proto_acts[sample_idx, top_target].view(
                        1, 1, *proto_acts.shape[-2:]
                    ),
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                ).flatten()
                after_map = torch.nn.functional.interpolate(
                    proto_acts_modified[sample_idx, top_target].view(
                        1, 1, *proto_acts.shape[-2:]
                    ),
                    size=(self.img_size, self.img_size),
                    mode="bilinear",
                    align_corners=False,
                ).flatten()
                before_region = before_map > torch.quantile(before_map, 0.9)
                after_region = after_map > torch.quantile(after_map, 0.9)
                union = (before_region | after_region).sum()
                intersection = (before_region & after_region).sum()
                score = torch.where(
                    union == 0,
                    union.new_zeros((), dtype=torch.float32),
                    (1 - intersection.float() / union.float()) * 100,
                )

            batch_scores.append(score.float())

        scores = torch.stack(batch_scores)
        self.total += scores.sum()
        self.count += scores.numel()

    def compute(self):
        return self.total / self.count.clamp_min(1)
    
    @staticmethod
    def update_spatial_alignment(
        metrics: List["SpatialMisalignmentScore"],
        protopnet,
        generator: torch.Generator,
        spatial_perturbation: str,
        spatial_noise_std: float,
        spatial_noise_eps: float,
        spatial_mask_fraction: float,
        forward_args: dict,
        forward_outputs: dict,
    ) -> None:
        """Update PAC, PRC, and PLC from original and perturbed activations."""
        try:
            proto_acts = forward_outputs["prototype_activations"]
        except KeyError:
            return

        try:
            proto_acts_modified = forward_outputs["prototype_activations_modified"]
        except KeyError:
            try:
                image = forward_args["img"]
            except KeyError as error:
                raise ValueError(
                    "Spatial alignment metrics require 'img' in forward_args "
                    "when modified activations are not provided."
                ) from error
            proto_acts_modified = _compute_modified_activations(
                protopnet=protopnet,
                image=image,
                proto_acts=proto_acts,
                targets=forward_args["target"],
                generator=generator,
                spatial_perturbation=spatial_perturbation,
                spatial_noise_std=spatial_noise_std,
                spatial_noise_eps=spatial_noise_eps,
                spatial_mask_fraction=spatial_mask_fraction,
            )

        prototype_class_identity = _get_prototype_class_identity(protopnet)
        for metric in metrics:
            metric.update(
                proto_acts=proto_acts,
                proto_acts_modified=proto_acts_modified,
                targets=forward_args["target"],
                prototype_class_identity=prototype_class_identity,
            )

def _get_prototype_class_identity(protopnet) -> torch.Tensor:
    """Return class identity for a ProtoPNext/ProtoPool-compatible model."""
    prototype_class_identity = getattr(protopnet, "prototype_class_identity", None)
    if prototype_class_identity is None:
        prototype_layer = getattr(protopnet, "prototype_layer", None)
        prototype_class_identity = getattr(
            prototype_layer, "prototype_class_identity", None
        )
    if not isinstance(prototype_class_identity, torch.Tensor):
        raise TypeError(
            "Spatial alignment requires a ProtoPNext/ProtoPool-compatible "
            "model with a tensor prototype_class_identity."
        )
    if prototype_class_identity.ndim not in (1, 2):
        raise ValueError(
            "Spatial alignment requires prototype_class_identity with one "
            "or two dimensions."
        )
    return prototype_class_identity


def _get_protected_boxes(
    protopnet,
    image: torch.Tensor,
    proto_acts: torch.Tensor,
    targets: torch.Tensor,
) -> list:
    """Map each sample's top target prototype location into an image box."""
    prototype_class_identity = _get_prototype_class_identity(protopnet).to(
        proto_acts.device
    )
    if prototype_class_identity.ndim == 2:
        prototype_classes = prototype_class_identity.argmax(dim=1)
    else:
        prototype_classes = prototype_class_identity

    _, _, activation_height, activation_width = proto_acts.shape
    image_height, image_width = image.shape[-2:]
    height_scale = image_height / activation_height
    width_scale = image_width / activation_width
    protected_boxes = []

    for sample_idx, target in enumerate(targets):
        target_prototypes = torch.where(prototype_classes == target)[0]
        if target_prototypes.numel() == 0:
            continue
        target_acts = proto_acts[sample_idx, target_prototypes]
        target_max_values = target_acts.flatten(start_dim=1).amax(dim=1)
        top_target = target_prototypes[target_max_values.argmax()]
        activation_map = proto_acts[sample_idx, top_target]
        location = torch.argmax(activation_map.flatten())
        activation_row = int(location // activation_width)
        activation_col = int(location % activation_width)

        center_row = round((activation_row + 0.5) * height_scale)
        center_col = round((activation_col + 0.5) * width_scale)
        radius_row = max(1, round(height_scale))
        radius_col = max(1, round(width_scale))
        top = max(0, center_row - radius_row)
        left = max(0, center_col - radius_col)
        bottom = min(image_height, center_row + radius_row)
        right = min(image_width, center_col + radius_col)
        protected_boxes.append((top, left, bottom, right))

    return protected_boxes


def _compute_modified_activations(
    protopnet,
    image: torch.Tensor,
    proto_acts: torch.Tensor,
    targets: torch.Tensor,
    generator: torch.Generator,
    spatial_perturbation: str,
    spatial_noise_std: float,
    spatial_noise_eps: float,
    spatial_mask_fraction: float,
) -> torch.Tensor:
    """Run a perturbed image through the model without changing its mode."""
    protected_boxes = _get_protected_boxes(protopnet, image, proto_acts, targets)
    modified_img = image
    if spatial_perturbation in {"gaussian", "gaussian_mask"}:
        modified_img = add_gaussian_noise(
            modified_img,
            generator,
            std=spatial_noise_std,
            eps=spatial_noise_eps,
            protected_boxes=protected_boxes,
        )
    if spatial_perturbation in {"mask", "gaussian_mask"}:
        modified_img = add_random_mask(
            modified_img,
            generator,
            fraction=spatial_mask_fraction,
            protected_boxes=protected_boxes,
        )
    was_training = protopnet.training
    try:
        protopnet.eval()
        with torch.no_grad():
            modified_output = protopnet(
                modified_img,
                return_prototype_layer_output_dict=True,
            )
        return modified_output["prototype_activations"].detach()
    finally:
        protopnet.train(was_training)
