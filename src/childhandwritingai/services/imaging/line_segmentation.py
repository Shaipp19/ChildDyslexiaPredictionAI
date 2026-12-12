"""Connected-component handwriting line segmentation."""

from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np

from childhandwritingai.services.imaging.preprocessing import (
    ImageArray,
    to_grayscale,
)


@dataclass(frozen=True)
class LineBounds:
    """A line crop rectangle in deskewed page coordinates (right/bottom exclusive)."""

    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class LineCrop:
    """One detected handwriting line and its image crop."""

    line_number: int
    bounds: LineBounds
    image: ImageArray
    component_count: int
    manually_corrected: bool = False


@dataclass(frozen=True)
class LineSegmentationResult:
    """Detected page lines, deskewed page, and retained unresolved marks."""

    image_id: str
    deskewed_page: ImageArray
    lines: tuple[LineCrop, ...]
    unresolved_components: tuple[LineBounds, ...]
    skew_angle: float
    warnings: tuple[str, ...]


@dataclass
class _Component:
    """Connected component geometry used while grouping text lines."""

    left: int
    top: int
    width: int
    height: int
    area: int
    center_y: float

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def segment_lines(image: ImageArray, image_id: str = "image") -> LineSegmentationResult:
    """Deskew a page, group text components, and preserve unresolved marks."""
    grayscale = to_grayscale(image)
    binary = _threshold_ink(grayscale)
    skew_angle = _estimate_skew(binary)
    deskewed = _rotate_page(image, skew_angle) if abs(skew_angle) >= 0.15 else image.copy()
    deskewed_gray = to_grayscale(deskewed)
    ink = _threshold_ink(deskewed_gray)
    text_ink = _remove_ruled_lines(ink)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        text_ink, connectivity=8
    )
    components = [
        _Component(
            left=int(stats[index, cv2.CC_STAT_LEFT]),
            top=int(stats[index, cv2.CC_STAT_TOP]),
            width=int(stats[index, cv2.CC_STAT_WIDTH]),
            height=int(stats[index, cv2.CC_STAT_HEIGHT]),
            area=int(stats[index, cv2.CC_STAT_AREA]),
            center_y=float(
                stats[index, cv2.CC_STAT_TOP]
                + stats[index, cv2.CC_STAT_HEIGHT] / 2
            ),
        )
        for index in range(1, component_count)
    ]

    height, width = deskewed_gray.shape
    minimum_height = max(5, int(height * 0.006))
    minimum_area = max(4, int(height * width * 0.000002))
    edge_margin_x = max(2, int(width * 0.04))
    edge_margin_y = max(2, int(height * 0.01))
    edge_component_indices = [
        index
        for index, component in enumerate(components)
        if component.height < height * 0.12
        and component.width < width * 0.16
        and (
            component.left < edge_margin_x
            or component.top < edge_margin_y
            or component.bottom > height - edge_margin_y
            or _is_right_edge_artifact(component, width)
        )
    ]
    text_indices = [
        index
        for index, component in enumerate(components)
        if component.height < height * 0.12
        and component.width < width * 0.16
        and component.left >= edge_margin_x
        and component.top >= edge_margin_y
        and component.bottom <= height - edge_margin_y
        and not _is_right_edge_artifact(component, width)
    ]
    core_indices = [
        index
        for index in text_indices
        if components[index].height >= minimum_height
        and components[index].area >= minimum_area
    ]
    if not core_indices:
        core_indices = [
            index
            for index in text_indices
            if components[index].area >= minimum_area
        ]

    if not core_indices:
        unresolved = tuple(
            LineBounds(
                component.left,
                component.top,
                component.right,
                component.bottom,
            )
            for component in components
        )
        warnings = ["No handwriting components were detected."]
        if unresolved:
            warnings.append(
                f"{len(unresolved)} components are retained for manual review."
            )
        return LineSegmentationResult(
            image_id=image_id,
            deskewed_page=deskewed,
            lines=(),
            unresolved_components=unresolved,
            skew_angle=skew_angle,
            warnings=tuple(warnings),
        )

    median_height = float(np.median([components[i].height for i in core_indices]))
    center_tolerance = max(6.0, median_height * 0.4)
    clusters = _cluster_components(core_indices, components, center_tolerance)
    clusters = _merge_neighboring_clusters(
        clusters, components, max(5.0, median_height * 0.3)
    )
    line_center_tolerance = max(20.0, median_height * 1.5)
    outlier_indices: list[int] = []
    for cluster in clusters:
        cluster_center = float(
            np.median([components[index].center_y for index in cluster])
        )
        outliers = [
            index
            for index in cluster
            if abs(components[index].center_y - cluster_center)
            > line_center_tolerance
        ]
        if outliers:
            outlier_set = set(outliers)
            cluster[:] = [index for index in cluster if index not in outlier_set]
            outlier_indices.extend(outliers)
    clusters = [cluster for cluster in clusters if cluster]

    primary_clusters: list[list[int]] = []
    small_clusters: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) >= 5:
            primary_clusters.append(cluster)
        else:
            small_clusters.append(cluster)

    if not primary_clusters:
        largest_cluster = max(clusters, key=len)
        primary_clusters.append(largest_cluster)
        small_clusters.remove(largest_cluster)

    line_components: list[tuple[list[int], int]] = []
    for cluster in primary_clusters:
        line_components.append((cluster, len(cluster)))

    attachment_margin = max(8.0, median_height * 0.35)
    horizontal_margin = max(40.0, median_height * 3)
    unresolved_indices: list[int] = []
    for cluster in small_clusters:
        destination = _nearest_line(
            cluster,
            components,
            line_components,
            attachment_margin * 2.5,
            horizontal_margin,
        )
        if destination is None:
            unresolved_indices.extend(cluster)
        else:
            line_components[destination][0].extend(cluster)
            line_components[destination] = (
                line_components[destination][0],
                line_components[destination][1] + len(cluster),
            )

    core_index_set = set(core_indices)
    minor_indices = [
        index
        for index in text_indices
        if index not in core_index_set
    ] + outlier_indices
    line_anchors = [
        (indices.copy(), component_count)
        for indices, component_count in line_components
    ]
    crop_marks: list[list[int]] = [[] for _ in line_anchors]
    unresolved: list[LineBounds] = [
        LineBounds(
            components[index].left,
            components[index].top,
            components[index].right,
            components[index].bottom,
        )
        for index in (*edge_component_indices, *unresolved_indices)
    ]
    for index in minor_indices:
        destination = _nearest_line(
            [index],
            components,
            line_anchors,
            attachment_margin,
            horizontal_margin,
        )
        if destination is None:
            component = components[index]
            unresolved.append(
                LineBounds(component.left, component.top, component.right, component.bottom)
            )
            continue
        line_components[destination][0].append(index)
        line_components[destination] = (
            line_components[destination][0],
            line_components[destination][1] + 1,
        )
        component = components[index]
        if component.area >= 4 and component.width >= 2 and component.height >= 2:
            crop_marks[destination].append(index)

    detected: list[tuple[LineBounds, list[int]]] = []
    padding_y = max(8, int(median_height * 0.3))
    padding_x = max(12, int(median_height * 0.35))
    for (anchor_indices, _), mark_indices in zip(line_anchors, crop_marks):
        indices = anchor_indices + mark_indices
        selected = [components[index] for index in indices]
        left = max(0, min(component.left for component in selected) - padding_x)
        top = max(0, min(component.top for component in selected) - padding_y)
        right = min(width, max(component.right for component in selected) + padding_x)
        bottom = min(height, max(component.bottom for component in selected) + padding_y)
        detected.append((LineBounds(left, top, right, bottom), indices))

    detected.sort(key=lambda item: (item[0].top, item[0].left))
    lines = tuple(
        LineCrop(
            line_number=number,
            bounds=bounds,
            image=deskewed[bounds.top : bounds.bottom, bounds.left : bounds.right].copy(),
            component_count=len(indices),
        )
        for number, (bounds, indices) in enumerate(detected, start=1)
    )
    warnings: list[str] = []
    excluded_count = len(components) - len(text_indices)
    if excluded_count:
        warnings.append(
            f"{excluded_count} ruling or page-edge components were excluded "
            "from line grouping."
        )
    if unresolved:
        warnings.append(
            f"{len(unresolved)} isolated components could not be confidently "
            "assigned to a line; they are retained for review."
        )
    if any(len(indices) < 4 for _, indices in detected):
        warnings.append(
            "One or more detected lines contain few connected components; "
            "review their boundaries."
        )
    if not lines:
        warnings.append("No handwriting lines were detected.")

    return LineSegmentationResult(
        image_id=image_id,
        deskewed_page=deskewed,
        lines=lines,
        unresolved_components=tuple(unresolved),
        skew_angle=skew_angle,
        warnings=tuple(warnings),
    )


def apply_manual_boundaries(
    image: ImageArray,
    image_id: str,
    boundaries: list[LineBounds],
    unresolved_components: tuple[LineBounds, ...] = (),
) -> LineSegmentationResult:
    """Rebuild line crops from user-corrected boundaries on a deskewed page."""
    height, width = image.shape[:2]
    if not boundaries:
        raise ValueError("At least one line boundary is required.")

    lines: list[LineCrop] = []
    for number, bounds in enumerate(
        sorted(boundaries, key=lambda item: (item.top, item.left)), start=1
    ):
        if not (
            0 <= bounds.left < bounds.right <= width
            and 0 <= bounds.top < bounds.bottom <= height
        ):
            raise ValueError("Line boundaries must be within the page and non-empty.")
        lines.append(
            LineCrop(
                line_number=number,
                bounds=bounds,
                image=image[bounds.top : bounds.bottom, bounds.left : bounds.right].copy(),
                component_count=0,
                manually_corrected=True,
            )
        )
    unresolved = tuple(
        mark
        for mark in unresolved_components
        if not any(
            bounds.left <= (mark.left + mark.right) / 2 <= bounds.right
            and bounds.top <= (mark.top + mark.bottom) / 2 <= bounds.bottom
            for bounds in boundaries
        )
    )
    warnings = ["Line boundaries were manually corrected."]
    if unresolved:
        warnings.append(
            f"{len(unresolved)} isolated components remain outside corrected "
            "line boundaries."
        )
    return LineSegmentationResult(
        image_id=image_id,
        deskewed_page=image.copy(),
        lines=tuple(lines),
        unresolved_components=unresolved,
        skew_angle=0.0,
        warnings=tuple(warnings),
    )


def create_segmentation_overlay(
    image: ImageArray,
    lines: tuple[LineCrop, ...],
    unresolved_components: tuple[LineBounds, ...] = (),
) -> ImageArray:
    """Draw detected line boundaries and unresolved marks over a page image."""
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    for line in lines:
        bounds = line.bounds
        cv2.rectangle(
            overlay,
            (bounds.left, bounds.top),
            (bounds.right - 1, bounds.bottom - 1),
            (40, 190, 40),
            2,
        )
        cv2.putText(
            overlay,
            f"Line {line.line_number}",
            (bounds.left, max(20, bounds.top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 120, 20),
            2,
            cv2.LINE_AA,
        )

    for bounds in unresolved_components:
        cv2.rectangle(
            overlay,
            (bounds.left, bounds.top),
            (max(bounds.left, bounds.right - 1), max(bounds.top, bounds.bottom - 1)),
            (0, 140, 255),
            1,
        )
    return overlay


def _threshold_ink(grayscale: ImageArray) -> ImageArray:
    smoothed = cv2.GaussianBlur(grayscale, (3, 3), sigmaX=0.6)
    minimum_dimension = min(smoothed.shape)
    if minimum_dimension < 3:
        return cv2.threshold(
            smoothed, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )[1]
    block_size = min(
        51,
        max(3, minimum_dimension if minimum_dimension % 2 else minimum_dimension - 1),
    )
    block_size = min(block_size, max(3, (minimum_dimension // 32) | 1))
    return cv2.adaptiveThreshold(
        smoothed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        10,
    )


def _remove_ruled_lines(ink: ImageArray) -> ImageArray:
    height, width = ink.shape
    kernel_width = min(width, max(20, width // 8))
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_width, 1)
    )
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal_kernel)
    horizontal_rows = (horizontal > 0).sum(axis=1)
    ruled_rows = horizontal_rows >= max(kernel_width, int(width * 0.16))

    kernel_height = min(height, max(20, height // 8))
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, kernel_height)
    )
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vertical_kernel)
    vertical_columns = (vertical > 0).sum(axis=0)
    ruled_columns = vertical_columns >= max(kernel_height, int(height * 0.16))

    rule_mask = np.zeros_like(ink)
    if np.any(ruled_rows):
        rule_mask[ruled_rows] = horizontal[ruled_rows]
    if np.any(ruled_columns):
        rule_mask[:, ruled_columns] = vertical[:, ruled_columns]
    if not np.any(rule_mask):
        return ink

    rule_mask = cv2.dilate(
        rule_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    )
    return cv2.bitwise_and(ink, cv2.bitwise_not(rule_mask))


def _estimate_skew(binary: ImageArray) -> float:
    height, width = binary.shape
    ys, xs = np.nonzero(binary)
    if len(xs) < 100:
        return 0.0
    margin_x = int(width * 0.03)
    margin_y = int(height * 0.03)
    inside = (
        (xs >= margin_x)
        & (xs < width - margin_x)
        & (ys >= margin_y)
        & (ys < height - margin_y)
    )
    xs = xs[inside].astype(np.float32)
    ys = ys[inside].astype(np.float32)
    if len(xs) < 100:
        return 0.0

    center_x, center_y = width / 2, height / 2
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-8.0, 8.01, 0.25):
        theta = radians(float(angle))
        rotated_y = (
            (ys - center_y) * cos(theta)
            - (xs - center_x) * sin(theta)
            + center_y
        )
        rows = np.clip(np.rint(rotated_y).astype(np.int32), 0, height - 1)
        projection = np.bincount(rows, minlength=height)
        score = float(np.dot(projection, projection))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def _rotate_page(image: ImageArray, angle: float) -> ImageArray:
    height, width = image.shape[:2]
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    border = 255 if image.ndim == 2 else tuple([255] * image.shape[2])
    return cv2.warpAffine(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def _cluster_components(
    indices: list[int],
    components: list[_Component],
    tolerance: float,
) -> list[list[int]]:
    ordered = sorted(indices, key=lambda index: components[index].center_y)
    clusters: list[list[int]] = []
    for index in ordered:
        if (
            not clusters
            or components[index].center_y
            - float(np.median([components[member].center_y for member in clusters[-1]]))
            > tolerance
        ):
            clusters.append([index])
        else:
            clusters[-1].append(index)
    return clusters


def _merge_neighboring_clusters(
    clusters: list[list[int]],
    components: list[_Component],
    vertical_gap: float,
) -> list[list[int]]:
    """Join fragments whose vertical spans overlap within the same text row."""
    ordered = sorted(
        clusters,
        key=lambda cluster: min(components[index].top for index in cluster),
    )
    merged: list[list[int]] = []
    for cluster in ordered:
        top = min(components[index].top for index in cluster)
        bottom = max(components[index].bottom for index in cluster)
        if merged:
            previous_bottom = max(
                components[index].bottom for index in merged[-1]
            )
            if max(0, top - previous_bottom) <= vertical_gap:
                merged[-1].extend(cluster)
                continue
        merged.append(list(cluster))
    return merged


def _nearest_line(
    component_indices: list[int],
    components: list[_Component],
    lines: list[tuple[list[int], int]],
    vertical_limit: float,
    horizontal_limit: float,
) -> int | None:
    selected = [components[index] for index in component_indices]
    top = min(component.top for component in selected)
    bottom = max(component.bottom for component in selected)
    left = min(component.left for component in selected)
    right = max(component.right for component in selected)
    best_index: int | None = None
    best_distance = float("inf")

    for line_index, (indices, _) in enumerate(lines):
        members = [components[index] for index in indices]
        line_top = min(component.top for component in members)
        line_bottom = max(component.bottom for component in members)
        line_left = min(component.left for component in members)
        line_right = max(component.right for component in members)
        vertical_distance = max(0, line_top - bottom, top - line_bottom)
        horizontal_distance = max(0, line_left - right, left - line_right)
        if (
            vertical_distance > vertical_limit
            or horizontal_distance > horizontal_limit
        ):
            continue
        distance = vertical_distance + horizontal_distance * 0.05
        if distance < best_distance:
            best_index, best_distance = line_index, distance
    return best_index


def _is_right_edge_artifact(component: _Component, image_width: int) -> bool:
    if component.right < image_width - 2:
        return False
    aspect_ratio = component.width / max(component.height, 1)
    return (component.width >= 20 and aspect_ratio > 6) or (
        component.width <= 6 and component.height >= 8
    )
