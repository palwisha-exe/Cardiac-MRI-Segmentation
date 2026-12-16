# Third-Party Notices

This file identifies major direct dependencies and the ACDC dataset attribution relevant to this research project. It is a practical notice, not a substitute for reviewing the license texts distributed with each package. The installed/resolved versions are recorded in `requirements.txt` and `requirements-lock.txt`; transitive dependencies may carry additional notices that are not exhaustively reproduced here.

## Direct software dependencies

| Component | Version pinned in project | License / notice |
|---|---:|---|
| PyTorch | 2.15.0 | BSD 3-Clause; [license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| MONAI | 1.6.2 | Apache License 2.0; [license](https://github.com/Project-MONAI/MONAI/blob/dev/LICENSE) |
| NumPy | 2.4.6 | BSD 3-Clause; [license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| SciPy | 1.17.1 | BSD 3-Clause; [license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| Matplotlib | 3.11.2 | Matplotlib License (PSF-based; see distributed license); [license](https://github.com/matplotlib/matplotlib/blob/main/LICENSE) |
| pandas | 3.1.2 | BSD 3-Clause; [license](https://github.com/pandas-dev/pandas/blob/main/LICENSE) |
| NiBabel | 5.5.0 | MIT; [license](https://github.com/nipy/nibabel/blob/master/LICENSE) |
| SimpleITK | 2.5.8 | Apache License 2.0; [license](https://github.com/SimpleITK/SimpleITK/blob/master/LICENSE) |
| Streamlit | 1.68.0 | Apache License 2.0; [license](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| pytest | 9.2.0 | MIT; [license](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |

The dependency lock also resolves supporting packages such as Altair, Pillow, PyArrow, Requests, and platform-specific PyTorch dependencies. Review the licenses and notices for all resolved packages in any redistributed software bundle; this concise table is not an exhaustive bill of materials. Package versions refer to the project's recorded environment and do not imply endorsement by upstream maintainers.

## ACDC dataset attribution

The project uses the Automated Cardiac Diagnosis Challenge (ACDC) dataset. The supplied archive terms state **CC BY-NC-SA 4.0** and further restrict use to non-commercial scientific research. Any use of ACDC material must comply with the terms applicable to the registered download, provide attribution, and include the required citation. **The ACDC dataset, including original images and masks, must not be redistributed.**

The project owner reports written permission by email from Professor Pierre-Marc Jodoin (Université de Sherbrooke) for this project: non-commercial research evaluation using the official test images and masks is allowed; aggregate metrics and segmentation figures may be published with attribution; only a few illustrative raw ACDC image examples may be shown; and model weights may be publicly shared for non-commercial research under CC BY-NC-SA 4.0 with dataset and paper citations. Any report using the official test cohort must disclose that use. This permission does not alter the dataset's underlying license, does not authorize dataset redistribution, and does not permit commercial use. No official test inference or test performance results have yet been produced; evaluation is pending a defensible resolution of the NIfTI geometry issue. The permission email is not included in this repository.

If model weights are distributed under this permission, apply **CC BY-NC-SA 4.0 to the weights** and provide the required attribution. This is distinct from the original project source code, which is All Rights Reserved under the root `LICENSE`. The project-code notice does not grant rights to the dataset, model weights, or dependencies. Do not infer permission for any use beyond the scope stated above from software dependency licenses or a project-code license.

Dataset license: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). Review the [legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) and the access agreement for the specific download.

Model-weight license when shared: [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/), as specified in the project-specific written permission.

Required citation:

> O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al., “Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?”, *IEEE Transactions on Medical Imaging*, vol. 37, no. 11, pp. 2514–2525, 2018. DOI: [10.1109/TMI.2018.2837502](https://doi.org/10.1109/TMI.2018.2837502).

## Project code license status

The original project code is covered by the root `LICENSE`: Copyright (c) 2026 Palwisha Mirani. All rights reserved. Without the copyright holder's prior written permission, no permission is granted to copy, modify, distribute, sublicense, or commercially use that original code, except where applicable law provides otherwise. This does not claim ownership of third-party components or ACDC materials; those remain subject to their own licenses and terms.
