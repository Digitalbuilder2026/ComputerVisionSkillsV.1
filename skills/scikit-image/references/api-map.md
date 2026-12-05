# Task → scikit-image 0.26 function map

All names verified present in `scikit-image==0.26.0`. API reference: https://scikit-image.org/docs/stable/api/api.html

| Task | Functions |
|---|---|
| Read / write | `io.imread(path, as_gray=False)`, `io.imsave(path, arr)`, `io.imread_collection(pattern)`; sample data `data.camera()`, `data.coins()`, `data.astronaut()`, `data.cells3d()` (download) |
| dtype | `util.img_as_float/ubyte/uint/int`, `util.invert`, `util.crop`, `util.random_noise`, `util.montage`, `util.view_as_windows/blocks` |
| Color | `color.rgb2gray`, `rgba2rgb`, `rgb2hsv/hsv2rgb`, `rgb2lab/lab2rgb`, `rgb2hed` (histology), `label2rgb`, `gray2rgb`, `deltaE_ciede2000` |
| Exposure | `exposure.equalize_hist`, `equalize_adapthist` (CLAHE), `rescale_intensity`, `adjust_gamma`, `adjust_log`, `adjust_sigmoid`, `histogram`, `match_histograms`, `is_low_contrast` |
| Smoothing / filters | `filters.gaussian`, `median`, `sobel`, `scharr`, `prewitt`, `roberts`, `laplace`, `farid`, `difference_of_gaussians`, `unsharp_mask`, `gabor`, `frangi/sato/meijering/hessian` (ridges, vessels), `rank.*` (local filters on uint8) |
| Thresholding | `filters.threshold_otsu`, `threshold_li`, `threshold_yen`, `threshold_triangle`, `threshold_isodata`, `threshold_mean`, `threshold_minimum`, `threshold_local`, `threshold_niblack`, `threshold_sauvola`, `threshold_multiotsu`, `apply_hysteresis_threshold`, `try_all_threshold` (plot) |
| Morphology | `morphology.erosion/dilation/opening/closing`, `white_tophat/black_tophat`, `remove_small_objects/holes(max_size=)`, `skeletonize`, `medial_axis`, `thin`, `convex_hull_image`, `convex_hull_object`, `area_opening/closing`, `reconstruction`, `h_maxima`, `local_maxima`, `flood_fill`; footprints `disk`, `ball`, `diamond`, `octagon`, `star`, `ellipse`, `footprint_rectangle` |
| Labeling / measure | `measure.label`, `regionprops`, `regionprops_table`, `find_contours(img, level)` (→ (row, col) arrays), `approximate_polygon`, `perimeter`, `euler_number`, `moments`, `moments_hu`, `centroid`, `shannon_entropy`, `profile_line`, `marching_cubes`, `ransac`, `CircleModel/EllipseModel/LineModelND.from_estimate`, `block_reduce`, `pearson_corr_coeff` |
| Segmentation | `segmentation.watershed`, `random_walker`, `slic`, `felzenszwalb`, `quickshift`, `chan_vese`, `morphological_chan_vese`, `morphological_geodesic_active_contour`, `active_contour`, `clear_border`, `expand_labels`, `find_boundaries`, `mark_boundaries`, `join_segmentations`, `relabel_sequential`, `flood` |
| Feature detection | `feature.canny`, `corner_harris`, `corner_shi_tomasi`, `corner_fast`, `corner_peaks`, `corner_subpix`, `blob_log/dog/doh`, `peak_local_max`, `ORB`, `SIFT`, `BRIEF`, `CENSURE`, `match_descriptors`, `plot_matched_features`, `hog`, `daisy`, `local_binary_pattern`, `graycomatrix/graycoprops` (texture), `match_template`, `multiscale_basic_features` |
| Transform | `transform.resize`, `rescale`, `rotate`, `warp`, `swirl`, `pyramid_gaussian`, `downscale_local_mean`, `integral_image`, `hough_line/hough_line_peaks`, `probabilistic_hough_line`, `hough_circle/hough_circle_peaks`, `hough_ellipse`, `radon/iradon`, `warp_polar`; transforms `Euclidean/Similarity/Affine/Projective/Polynomial/PiecewiseAffine/ThinPlateSplineTransform` (`.from_estimate`) |
| Registration | `registration.phase_cross_correlation`, `optical_flow_tvl1`, `optical_flow_ilk` |
| Restoration | `restoration.denoise_tv_chambolle`, `denoise_tv_bregman`, `denoise_bilateral`, `denoise_wavelet`, `denoise_nl_means`, `estimate_sigma`, `calibrate_denoiser`, `rolling_ball`, `inpaint_biharmonic`, `richardson_lucy`, `wiener`, `unsupervised_wiener`, `unwrap_phase` |
| Metrics | `metrics.structural_similarity`, `peak_signal_noise_ratio`, `mean_squared_error`, `normalized_root_mse`, `adapted_rand_error`, `variation_of_information`, `hausdorff_distance`, `contingency_table` |
| Drawing | `draw.line`, `line_aa`, `disk`, `circle_perimeter`, `ellipse`, `polygon`, `polygon_perimeter`, `rectangle`, `rectangle_perimeter`, `bezier_curve`, `random_shapes` |
| Graph | `graph.MCP`, `route_through_array`, `rag_mean_color`, `cut_threshold`, `cut_normalized`, `pixel_graph` |
| ML helpers | `future.fit_segmenter`, `predict_segmenter`, `TrainableSegmenter` (with scikit-learn) |
