from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .annotations import NoduleAnnotation, parse_annotation_xml
from .dicom import build_nodule_mask, load_dicom_series


class LIDCDataset(Dataset):
    def __init__(
        self,
        root: Path | str,
        cache: bool = False,
        transform=None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.cache = cache
        self.samples: List[Dict[str, object]] = []
        for study_dir in sorted(self.root.iterdir()):
            if not study_dir.is_dir():
                continue
            xml_files = list(study_dir.glob("*.xml"))
            if not xml_files:
                continue
            annotations = parse_annotation_xml(xml_files[0])
            self.samples.append({
                "study_dir": study_dir,
                "xml_path": xml_files[0],
                "annotations": annotations,
            })
        if not self.samples:
            raise ValueError(f"No valid studies found under {self.root}")
        self._cache: Dict[int, Dict[str, object]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _load_item(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        study_dir = sample["study_dir"]
        volume_np, meta = load_dicom_series(study_dir)
        mask_np = build_nodule_mask(volume_np.shape, sample["annotations"], meta)
        volume = torch.from_numpy(volume_np).unsqueeze(0)  # (1, Z, Y, X)
        mask = torch.from_numpy(mask_np.astype("float32")).unsqueeze(0)
        batch: Dict[str, object] = {
            "volume": volume,
            "mask": mask,
            "meta": meta,
            "annotations": sample["annotations"],
        }
        if self.transform:
            batch = self.transform(batch)
        return batch

    def __getitem__(self, idx: int) -> Dict[str, object]:
        if self.cache and idx in self._cache:
            return self._cache[idx]
        item = self._load_item(idx)
        if self.cache:
            self._cache[idx] = item
        return item


__all__ = ["LIDCDataset"]
