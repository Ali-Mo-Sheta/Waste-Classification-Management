# Real Dataset EDA

All values below were measured from the extracted source dataset; no synthetic samples were used.

- Images: 10464; decoded images: 10464; corrupt/unreadable: 0.
- Formats: JPEG: 10464.
- Image file size (bytes): {'count': 10464, 'min': 4188, 'median': 16569.5, 'mean': 19151.321769877675, 'max': 67006}.
- Width distribution (pixels): {'count': 10464, 'min': 416, 'median': 416.0, 'mean': 416.0, 'max': 416}.
- Height distribution (pixels): {'count': 10464, 'min': 416, 'median': 416.0, 'mean': 416.0, 'max': 416}.
- Aspect ratio (width/height): {'count': 10464, 'min': 1.0, 'median': 1.0, 'mean': 1.0, 'max': 1.0}.
- Bounding boxes: 74073 valid instances.
- Normalized box width: {'count': 74073, 'min': 0.003605769230769231, 'median': 0.1346153846153846, 'mean': 0.23020155727354202, 'max': 1.0}.
- Normalized box height: {'count': 74073, 'min': 0.003605769230769231, 'median': 0.1466346153846154, 'mean': 0.2461801585546067, 'max': 1.0}.
- Normalized box area: {'count': 74073, 'min': 2.311390532544379e-05, 'median': 0.0199010724852071, 'mean': 0.09990975626675941, 'max': 0.995198086168639}.
- Objects per image frequency: `reports/tables/objects_per_image.csv`.
- Multi-class images: 1066.

## Class counts

| 0 | BIODEGRADABLE | 2287 | 45395 | 61.3% |
| 1 | CARDBOARD | 1502 | 4696 | 6.3% |
| 2 | GLASS | 2684 | 7809 | 10.5% |
| 3 | METAL | 1898 | 5841 | 7.9% |
| 4 | PAPER | 1768 | 4387 | 5.9% |
| 5 | PLASTIC | 1464 | 5945 | 8.0% |

## Charts and tables

See `reports/figures/` for distributions and `reports/tables/` for image-level, box-level,
class, split, co-occurrence, and suspicious-sample CSVs. Sample visualization files are under
`reports/samples/annotated/`.
