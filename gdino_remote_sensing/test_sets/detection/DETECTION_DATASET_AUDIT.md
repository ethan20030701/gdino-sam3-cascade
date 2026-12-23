# Detection Dataset Audit

Generated: 2026-08-01

## detection_validation_20.jsonl (original)

- **20 inference requests on 4 unique images**
- P0864_0023.png appears 9 times
- P1508_0031.png appears 4 times
- P1390_0020.png appears 4 times
- P1809_0017.png appears 3 times
- Purpose: prompt stress testing (multi-class, negative, unknown, duplicate, NMS)
- Three identical-prompt requests confirmed deterministic (see DETERMINISM_AUDIT.md)
- Copied to `detection_prompt_stress_20.jsonl` for preservation

## detection_validation_20_unique.jsonl (new)

- **20 inference requests on 20 unique images**
- No duplicate image paths
- No duplicate sample IDs
- Single-class prompt per image
- No multi-class, no duplicate-class, no unknown-class prompts

### Category Distribution

| category | count |
|----------|-------|
| ship | 4 |
| vehicle | 4 |
| airplane | 3 |
| storage tank | 3 |
| windmill | 3 |
| negative | 3 |

### Sample Type Distribution

| type | count |
|------|-------|
| regular | 6 |
| sparse | 4 |
| dense_small_objects | 4 |
| edge_case | 3 |
| negative | 3 |

### Image List

| sample_id | image | prompt | type |
|-----------|-------|--------|------|
| detuniq_001 | P0864_0023.png | ship | dense_small_objects |
| detuniq_002 | P6687_0142.png | ship | dense_small_objects |
| detuniq_003 | P0961_0034.png | ship | sparse |
| detuniq_004 | P0990_0009.png | ship | edge_case |
| detuniq_005 | 09495_0000.png | vehicle | dense_small_objects |
| detuniq_006 | P4151_0106.png | vehicle | sparse |
| detuniq_007 | P1471_0076.png | vehicle | regular |
| detuniq_008 | P8656_0147.png | vehicle | edge_case |
| detuniq_009 | P1390_0020.png | airplane | dense_small_objects |
| detuniq_010 | P1376_0068.png | airplane | sparse |
| detuniq_011 | P2802_0118.png | airplane | edge_case |
| detuniq_012 | 09717_0000.png | storage tank | regular |
| detuniq_013 | P2733_0008.png | storage tank | regular |
| detuniq_014 | P2709_0021.png | storage tank | sparse |
| detuniq_015 | 09034_0000.png | windmill | regular |
| detuniq_016 | 08372_0000.png | windmill | regular |
| detuniq_017 | 08959_0000.png | windmill | regular |
| detuniq_018 | P1809_0017.png | ship . (neg) | negative |
| detuniq_019 | P1854_0085.png | windmill . (neg) | negative |
| detuniq_020 | P4151_0008.png | storage tank . (neg) | negative |

### Validation

| check | result |
|-------|--------|
| All JSON lines parseable | ✅ |
| 20 unique image paths | ✅ |
| 20 unique sample IDs | ✅ |
| All images exist on disk | ✅ |
| class_names match instruction | ✅ |
| Negative samples correctly flagged | ✅ |
| No duplicate images | ✅ |

### SHA256

```
d14965eb5069d1427fedabfafb412f2642dff41adfd17771eed32bd03bb06dec
```