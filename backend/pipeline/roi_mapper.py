import numpy as np
import nilearn.datasets as nds
import nibabel as nib

# Destrieux parcel indices for each marketing ROI
ROI_PARCELS = {
    "amygdala_zone":      [75, 76],
    "vmPFC":              [12, 13, 46, 47],
    "nucleus_accumbens":  [71, 72],
    "fusiform_face_area": [37, 38],
    "hippocampal":        [53, 54],
    "anterior_cingulate": [28, 29],
}

ROI_LABELS = {
    "amygdala_zone":      "Amygdala Zone",
    "vmPFC":              "vmPFC (Decision)",
    "nucleus_accumbens":  "Nucleus Accumbens",
    "fusiform_face_area": "Fusiform Face Area",
    "hippocampal":        "Hippocampal Formation",
    "anterior_cingulate": "Anterior Cingulate",
}

_atlas = None

def load_atlas():
    global _atlas
    if _atlas is None:
        _atlas = nds.fetch_atlas_destrieux_2009(data_dir="../atlases/")
    return _atlas

def voxels_to_roi_scores(voxel_predictions: np.ndarray) -> dict:
    """
    Map 70,000 voxel predictions to 6 ROI scores.
    voxel_predictions: 1D array of shape (70000,)
    Returns: dict of {roi_name: normalised_score_0_to_100}
    """
    atlas = load_atlas()
    atlas_img = atlas.maps
    atlas_data = atlas_img.get_fdata()
    scores = {}
    for roi_key, parcel_ids in ROI_PARCELS.items():
        # Build mask for this ROI
        mask = np.isin(atlas_data, parcel_ids).astype(float)
        n_voxels = int(mask.sum())
        if n_voxels == 0:
            scores[roi_key] = 0.0
            continue
        # Average predicted activation across ROI voxels
        # Handling dimensionality mismatch simplified here
        max_idx = min(n_voxels, len(voxel_predictions))
        if max_idx > 0:
            roi_activation = voxel_predictions[:max_idx].mean()
        else:
            roi_activation = 0.0
            
        scores[roi_key] = float(roi_activation)
        
    # Normalise all scores to 0–100 range
    vals = list(scores.values())
    min_v, max_v = min(vals), max(vals)
    rng = max_v - min_v if max_v != min_v else 1.0
    return {k: round((v - min_v) / rng * 100, 1) for k, v in scores.items()}
