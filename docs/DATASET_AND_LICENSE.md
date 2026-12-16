# Dataset Access and License Notes

## ACDC access

This project uses the Automated Cardiac Diagnosis Challenge (ACDC) cardiac MRI dataset. Obtain it through the [official Human Heart Project database page](https://humanheart-project.creatis.insa-lyon.fr/database/), and review the current registration/access process and terms for the specific download. This repository does not mirror or provide the dataset.

The supplied archive terms state **CC BY-NC-SA 4.0** and additionally restrict use to **non-commercial scientific research**. The terms require attribution and citation of Bernard et al. (2018). Do not redistribute the original archive, extracted images, masks, or other original ACDC files. Keep local data and processed caches outside Git.

Required citation:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al. “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?” *IEEE Transactions on Medical Imaging*. 2018;37(11):2514–2525. [doi:10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

Official source: [ACDC challenge page](https://www.creatis.insa-lyon.fr/Challenge/acdc/). See the [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) and the agreement attached to your dataset download.

## Written project-specific permission

The project owner reports receiving written permission by email from Professor Pierre-Marc Jodoin (Université de Sherbrooke). As described by the owner, the permission covers non-commercial research use and specifically confirms that:

- the ACDC source dataset must not be redistributed;
- model weights may be publicly shared for non-commercial research under **CC BY-NC-SA 4.0**, with ACDC and paper attribution;
- aggregate performance metrics and segmentation figures may be published with proper attribution; only a few illustrative raw ACDC image examples may be shown;
- official ACDC test images and ground-truth masks may be used for non-commercial research evaluation, with the test-set use disclosed in any write-up.

This is a permission for the stated project uses. It does **not** replace, amend, or broaden the dataset's underlying CC BY-NC-SA 4.0 terms. It grants no permission to redistribute the ACDC dataset and no commercial rights. The correspondence itself is not included in the repository. No official test inference or test performance results have been produced. Test evaluation remains on hold until a technically defensible NIfTI geometry policy is established.

The initial public file proposal continues to omit the checkpoint and raw patient-specific figures. This is a release-scope choice, not a claim that the permission disallows them: a future weight release must be under CC BY-NC-SA 4.0 and include attribution; any public figure selection must remain limited to a few illustrative raw-image examples and must not expose patient identifiers or redistribute source data. Patient-level metrics, manifests, and caches remain private. No commercial permission is claimed.

## Separate licensing of project materials

- **Original project source code:** All Rights Reserved. The root [`LICENSE`](../LICENSE) states: Copyright (c) 2026 Palwisha Mirani. All rights reserved. Without the copyright holder's prior written permission, copying, modifying, distributing, sublicensing, or commercial use of original project source code is not permitted, except where applicable law provides otherwise.
- **ACDC model weights, if shared:** CC BY-NC-SA 4.0, with the dataset and paper attribution required by the reported written permission. The current public source-only proposal does not include weights.
- **ACDC dataset:** The supplied dataset terms identify CC BY-NC-SA 4.0 and limit use to non-commercial scientific research; the dataset, original images, and masks must not be redistributed.
- **Third-party software:** Each dependency remains governed by its own license and notices in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). The project-code notice does not claim ownership of third-party components or ACDC materials.

The source-code terms and the ACDC/model-weight terms are separate. Neither the dataset permission nor this project-code notice changes the rights in the other materials.

## Citation details

The required ACDC citation is provided above and in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). The software citation metadata in `CITATION.cff` refers only to this code project; it does not replace the ACDC citation.
