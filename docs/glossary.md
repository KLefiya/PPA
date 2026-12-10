# Domain glossary

Just enough semiconductor vocabulary to read the results and talk to process
engineers. Chinese terms are given because they are what appears in job postings
and in conversations with Chinese fabs and equipment makers.

| Term | 中文 | Meaning | Where it matters here |
|---|---|---|---|
| Wafer / die | 晶圆 / 晶粒 | A silicon disc carrying hundreds to thousands of chips; each chip is a die | Each cell of a wafer map is one die |
| Lot | 批次 | A group of wafers (usually 25) processed together through the same tools | Sister wafers are correlated, so splits group by lot |
| Yield | 良率 | Share of good dies | A wafer map shows yield directly |
| Wafer (bin) map | 晶圆图 | Pass/fail of every die after electrical test | WM-811K: 0 no die, 1 pass, 2 fail |
| Wafer sort / CP test | 晶圆测试 / CP 测试 | Probe test of each die before packaging | Source of the wafer maps |
| Spatial signature | 空间特征 | The shape formed by failing dies | Different shapes point to different process causes |
| Inspection / metrology | 检测 / 量测 | Inspection finds defects; metrology measures dimensions, film thickness, overlay | Optical inspection tools feed SEM review and ADC |
| Bright-field / dark-field | 明场 / 暗场 | Reflected vs scattered-light illumination | Different imaging gives different image statistics (domain shift) |
| Review | 复检 | High-magnification SEM images of suspected defects | Images classified by image-level ADC (project A+) |
| ADC | 自动缺陷分类 | Automatic defect classification | The task of this project |
| DOI / nuisance | 关键缺陷 / 干扰缺陷 | Yield-relevant defects vs false or harmless detections | The core trade-off of inspection sensitivity |
| Purity / rejection rate | 纯度 / 拒判率 | Purity: accuracy of the automatically classified defects. Rejection: share sent to a human | Headline operating metric for M2 |
| Overlay | 套刻 | Alignment error between two patterned layers | A metrology product line, not used here |
| Mask / reticle | 掩模 / 光罩 | The "negative" used in lithography; one defect repeats in every exposure field | Context for reference-comparison inspection (A+) |

## WM-811K classes and common hypotheses

These are general hypotheses from vendor material, not fab-specific facts; use them
as starting points when explaining confusions.

| Pattern | Looks like | Common suspected causes |
|---|---|---|
| Center | failures clustered at the centre | coating / spin non-uniformity, chamber centre effects |
| Donut | a ring between centre and edge | resist re-deposition, spin effects |
| Edge-Ring | a band along the whole edge | deposition / etch edge effects |
| Edge-Loc | a cluster on part of the edge | handling contact, local edge faults |
| Loc | a cluster inside the wafer | local process issue |
| Scratch | a line or arc across dies | handling scratches, CMP |
| Random | unstructured scatter | particles, baseline contamination |
| Near-full | almost every die fails | gross failure (wrong recipe, skipped step) |
| none | no pattern | |
