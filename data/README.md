# data/

No images and no grades are distributed here; each dataset must be obtained from its provider under its own licence.

After running `scripts/07_release/export_release_files.py` this folder holds:

| File | Columns | Content |
|---|---|---|
| `splits.csv` | dataset, image_id, group, fold | The 52,945 images kept after cleaning; `group` joins duplicates and images of the same patient; `fold` (0-4) is the StratifiedGroupKFold(5, seed 0) fold used for every run |
| `dropped_images.csv` | dataset, image_id, duplicate_group, reason | The 470 images removed (near-black, duplicate copies, duplicates with conflicting grades) |
| `messidor2_groups.csv` | image_id, group | MESSIDOR-2 patient groups (MESSIDOR-2 is used only as an external test set) |

Grades are recovered by joining on `image_id` with each dataset's own label file.
