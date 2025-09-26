# -*- coding: utf-8 -*-
"""Streamlit UI cho trợ lý phát hiện nốt phổi."""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import streamlit as st
import torch

from nodule_ai.annotations import NoduleAnnotation, parse_annotation_xml
from nodule_ai.dicom import load_dicom_series
from nodule_ai.inference import analyze_nodules, infer_nodules, postprocess_nodules
from nodule_ai.model import UNet3D


def load_model(checkpoint_bytes: bytes | None) -> UNet3D:
    model = UNet3D()
    if checkpoint_bytes is None:
        return model
    buffer = io.BytesIO(checkpoint_bytes)
    state = torch.load(buffer, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:  # pragma: no cover - UI feedback
        raise RuntimeError(
            "Không thể nạp checkpoint: cấu trúc khác với mô hình hiện tại."
        ) from exc
    return model


def save_uploaded_files(files: Sequence[Any], target_dir: Path) -> None:
    for uploaded in files:
        destination = target_dir / uploaded.name
        destination.write_bytes(uploaded.getbuffer())
        if destination.suffix.lower() == ".zip":
            with zipfile.ZipFile(destination) as archive:
                archive.extractall(target_dir)
            destination.unlink(missing_ok=True)


def load_annotations(xml_file: Any | None, tmp_dir: Path) -> List[NoduleAnnotation]:
    if xml_file is None:
        return []
    xml_path = tmp_dir / "annotations.xml"
    xml_path.write_bytes(xml_file.getbuffer())
    return parse_annotation_xml(xml_path)


def overlay_slice(volume: np.ndarray, mask: np.ndarray, index: int) -> np.ndarray:
    base = (volume[index] * 255).clip(0, 255).astype(np.uint8)
    slice_mask = mask[index].astype(bool)
    rgb = np.stack([base, base, base], axis=-1)
    rgb[slice_mask] = [255, 0, 0]
    return rgb


def format_summary(summary: List[dict]) -> List[dict]:
    formatted = []
    for item in summary:
        centroid = item.get("centroid") or [0.0, 0.0, 0.0]
        formatted.append(
            {
                "detected_id": item.get("detected_id"),
                "voxels": item.get("voxel_count"),
                "centroid_z": round(float(centroid[0]), 2),
                "centroid_y": round(float(centroid[1]), 2),
                "centroid_x": round(float(centroid[2]), 2),
                "matched_annotation": item.get("matched_annotation"),
                "malignancy": item.get("malignancy_score"),
            }
        )
    return formatted


def run_inference(
    dicom_files: Sequence[Any],
    annotation_file: Any | None,
    checkpoint_file: Any | None,
    threshold: float,
    min_voxels: int,
) -> None:
    if not dicom_files:
        st.warning("Vui lòng tải lên ít nhất một file DICOM hoặc gói ZIP chứa loạt ảnh.")
        return
    try:
        checkpoint_bytes = checkpoint_file.getbuffer() if checkpoint_file else None
        model = load_model(checkpoint_bytes)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    with st.spinner("Đang xử lý..."):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            series_dir = tmp_path / "dicom"
            series_dir.mkdir(parents=True, exist_ok=True)
            save_uploaded_files(dicom_files, series_dir)
            try:
                volume_np, meta = load_dicom_series(series_dir)
            except ValueError as exc:
                st.error(f"Không tìm thấy ảnh DICOM hợp lệ: {exc}")
                return
            annotations = load_annotations(annotation_file, tmp_path)
            volume_tensor = torch.from_numpy(volume_np).unsqueeze(0)
            binary_mask = infer_nodules(model, volume_tensor, threshold=threshold)
            try:
                nodules = postprocess_nodules(binary_mask, min_voxels=min_voxels)
            except ImportError:
                st.error("Cần cài scipy để hậu xử lý. Vui lòng chạy `pip install scipy` rồi thử lại.")
                return
            summary = analyze_nodules(nodules, annotations, meta)

    st.success("Hoàn tất phân tích!")
    st.metric("Số nốt được phát hiện", len(summary))
    if summary:
        st.write("Chi tiết từng nốt:")
        st.table(format_summary(summary))
        with st.expander("Thông tin chi tiết (dạng JSON)"):
            st.json(summary)
    else:
        st.info("Không phát hiện nốt nào với ngưỡng hiện tại.")

    if volume_np.size == 0:
        return
    st.write(f"Volume có kích thước: {volume_np.shape[0]}x{volume_np.shape[1]}x{volume_np.shape[2]}")
    slice_index = st.slider("Chọn lát cắt để xem", 0, volume_np.shape[0] - 1, volume_np.shape[0] // 2)
    overlay = overlay_slice(volume_np, binary_mask, slice_index)
    st.image(overlay, caption=f"Lát cắt {slice_index} với vùng nốt tô đỏ", clamp=True)


def main() -> None:
    st.set_page_config(page_title="Lung Nodule Assistant", layout="wide")
    st.title("AI hỗ trợ phát hiện nốt phổi")
    st.write(
        "Tải lên một loạt ảnh CT định dạng DICOM (có thể nén ZIP). "
        "Có thể kèm file XML (LIDC) để so sánh với đánh giá của bác sĩ."
    )

    with st.sidebar:
        st.header("Thiết lập")
        threshold = st.slider("Ngưỡng xác suất", 0.1, 0.9, 0.5, 0.05)
        min_voxels = st.slider("Số voxel tối thiểu cho mỗi nốt", 5, 500, 50, 5)
        checkpoint_file = st.file_uploader("Checkpoint mô hình (.pt/.pth)", type=["pt", "pth"])

    dicom_files = st.file_uploader(
        "Ảnh DICOM hoặc gói ZIP",
        type=["dcm", "zip"],
        accept_multiple_files=True,
    )
    annotation_file = st.file_uploader("(Tùy chọn) File XML LIDC", type=["xml"])

    if st.button("Phân tích"):
        run_inference(dicom_files, annotation_file, checkpoint_file, threshold, min_voxels)


if __name__ == "__main__":
    main()
