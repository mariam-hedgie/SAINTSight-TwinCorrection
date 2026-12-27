# Reference papers

Download PDFs into this folder (they're git-ignored).

- Mao, Creighton, Taylor, Sahu. *Speak, Segment, Track, Navigate: An Interactive System for Video-Guided Skull-Base Surgery*. arXiv 2603.16024. https://arxiv.org/abs/2603.16024 (most recent SMARTS undergrad work)
- Shu et al. *Twin-S: a digital twin for skull base surgery*. IJCARS 18(6), 2023. https://doi.org/10.1007/s11548-023-02863-9
- Munawar et al. *Fully immersive virtual reality for skull-base surgery: surgical training and beyond*. IJCARS 19(1), 2024. https://doi.org/10.1007/s11548-023-02956-5
- Munawar et al. *Virtual reality for synergistic surgical training and data generation* (original volumetric_drilling). https://arxiv.org/abs/2111.08097
- Li et al. *TATOO: vision-based joint tracking of anatomy and tool for skull-base surgery*. IJCARS 18(7), 2023. https://arxiv.org/abs/2212.14131 (code: https://github.com/mli0603/tatoo)
- Wen et al. *FoundationStereo: Zero-Shot Stereo Matching*. CVPR 2025. https://github.com/NVlabs/FoundationStereo
- Yao, Taylor, Goldberg, et al. *A C-arm fluoroscopy-guided progressive cut refinement strategy using a surgical robot*. Computer Aided Surgery 5:373–390, 2000. https://doi.org/10.3109/10929080009148898

## Shape, observability and error metrics (searched 2026-12-16)

- Gelfand, Ikemoto, Rusinkiewicz, Levoy. *Geometrically stable sampling for the ICP algorithm*. 3DIM 2003. https://www.cs.princeton.edu/~smr/papers/stabicp
  - Finds poorly constrained pose directions from the ICP covariance matrix.
- Zhang, Kaess, Singh. *On degeneracy of optimization-based state estimation problems*. ICRA 2016. https://www.cs.cmu.edu/~kaess/pub/Zhang16icra.html
  - Solves only along well-constrained directions.
- Tuna et al. *Informed, Constrained, Aligned: degeneracy-aware point cloud registration in the wild*. IEEE T-FR. https://arxiv.org/abs/2408.11809
- Bucher et al. *Metric surface reconstruction of neurosurgical scenes from monocular operating microscope images and microscope pose*. arXiv 2607.22773, preprint. https://arxiv.org/abs/2607.22773
  - Phantom study; the deeper corridor phantom reconstructed worse (1.95-2.33 mm vs 1.02-1.52 mm).
- Bartholomew et al. *Trackerless surface reconstruction-based navigation with exoscopic trans-mastoid surgery*. Otolaryngol Head Neck Surg 174(1), 2026. https://pmc.ncbi.nlm.nih.gov/articles/PMC13006913/
- Mangulabnan et al. *An endoscopic chisel: intraoperative imaging carves 3D anatomical models*. arXiv 2402.11840. https://arxiv.org/abs/2402.11840
- Reinke et al. *Understanding metric-related pitfalls in image analysis validation*. Nature Methods, 2024. https://arxiv.org/abs/2302.01790
- Note: Shu et al. (Twin-S, above) found no significant correlation between drilling depth and error.

## Chipping at edges and corners (searched 2026-12-16)

- Chai, Lawn. *Edge chipping of brittle materials: effect of side-wall inclination and loading angle*. Int J Fract 145:159-165, 2007. https://www.nist.gov/publications/edge-chipping-brittle-materials-effect-side-wall-inclination-and-loading-angle
  - Read. Chip load = beta * Kc * h^1.5 (h = distance from edge, Kc = toughness); beta drops as the edge gets sharper. Glass, static Vickers indenter.
- Chai, Lawn. *A universal relation for edge chipping from sharp contacts in brittle materials*. Acta Mater 55:2555-2561, 2007. (Cited by the above; not read.)
- Quinn et al., edge chipping of dental restorative materials. https://pmc.ncbi.nlm.nih.gov/articles/PMC4154344 (search summary only; page not read.)
- No paper found on dental stone chipping under a burr, or on chipping in a drilling simulator.

## Hardware

- Intel RealSense Depth Module D450 (stereo depth). From Munawar (2026-12-16). https://www.intel.com/content/www/us/en/products/sku/212559/intel-realsense-depth-module-d450/specifications.html
  - Specs not checked yet.
