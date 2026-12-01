# FreshDistill v2: automatic summary

- Data: 758 photos, 924 crops; 280 photos carry an EXIF rotation (338 crops were mis-cropped in v1).

## Test macro-F1 (mean ± std over splits)

| arm | F1 | QWK | rotten→fresh | ECE (TS) | params (M) | splits |
|---|---|---|---|---|---|---|
| teacher dinov2_vitb14 | 88.7 ± 2.4 | 0.971 | 0.0% | 5.0% | 85.7 | 5 |
| deit_tiny KD-cf <- dinov2_vitb14 | 88.4 ± 2.8 | 0.968 | 0.3% | 4.3% | 5.5 | 5 |
| deit_tiny CE | 87.8 ± 3.1 | 0.963 | 1.1% | 5.1% | 5.5 | 5 |
| deit_tiny KD-cf <- convnext_t_in1k | 87.7 ± 2.2 | 0.958 | 0.6% | 6.0% | 5.5 | 5 |
| teacher convnext_t_in1k | 86.9 ± 3.1 | 0.967 | 0.0% | 5.4% | 27.8 | 5 |
| mnv3_large CE | 86.3 ± 1.9 | 0.950 | 1.7% | 5.6% | 4.2 | 5 |
| effnet_b0 CE | 86.0 ± 2.6 | 0.954 | 0.9% | 6.8% | 4.0 | 5 |
| effnet_b0 KD-cf <- dinov2_vitb14 | 85.9 ± 3.6 | 0.952 | 1.1% | 5.8% | 4.0 | 5 |
| mnv3_large KD-cf <- dinov2_vitb14 | 85.9 ± 3.0 | 0.950 | 1.2% | 6.2% | 4.2 | 5 |
| mnv3_small KD-insample <- convnext_t_in1k | 85.4 ± 2.7 | 0.958 | 0.6% | 6.1% | 1.5 | 5 |
| mnv3_small CE +bg | 85.2 ± 1.8 | 0.945 | 1.1% | 6.8% | 1.5 | 5 |
| mnv3_small KD-cf <- dinov2_vitb14 | 85.1 ± 2.5 | 0.954 | 0.6% | 6.3% | 1.5 | 5 |
| effnet_b0 KD-cf <- convnext_t_in1k | 85.1 ± 2.9 | 0.945 | 1.2% | 6.0% | 4.0 | 5 |
| mnv3_small KD-cf <- dinov2_vitb14 +bg | 85.1 ± 3.2 | 0.953 | 0.9% | 5.8% | 1.5 | 5 |
| mnv3_small CE | 84.8 ± 2.4 | 0.952 | 0.3% | 5.5% | 1.5 | 5 |
| mnv3_small KD-cf <- convnext_t_in1k | 84.7 ± 2.2 | 0.950 | 0.3% | 6.1% | 1.5 | 5 |
| mnv3_large KD-cf <- convnext_t_in1k | 84.6 ± 1.1 | 0.947 | 1.2% | 5.0% | 4.2 | 5 |
| mnv3_small KD-insample <- dinov2_vitb14 | 83.5 ± 1.6 | 0.950 | 0.3% | 6.3% | 1.5 | 5 |

## Paired effects (Δ macro-F1, pp, 95% hierarchical-bootstrap CI)

Model hyperparameters were tuned on s0's training folds, which are the test folds of s2–s4. The s0+s1 columns use only splits whose test folds never entered HPO.

| arm | vs | Δ all splits | CI | splits improved | Δ s0+s1 | CI s0+s1 |
|---|---|---|---|---|---|---|
| deit_tiny KD-cf <- convnext_t_in1k | deit_tiny CE | -0.1 | [-2.5, +2.8] | 2/5 | -2.8 | [-5.4, +1.0] |
| deit_tiny KD-cf <- dinov2_vitb14 | deit_tiny CE | +0.6 | [-1.6, +3.7] | 2/5 | -3.3 | [-6.2, +1.6] |
| effnet_b0 KD-cf <- convnext_t_in1k | effnet_b0 CE | -0.9 | [-3.6, +2.1] | 3/5 | +1.0 | [-2.2, +5.4] |
| effnet_b0 KD-cf <- dinov2_vitb14 | effnet_b0 CE | -0.1 | [-2.9, +2.6] | 4/5 | -1.0 | [-6.2, +3.8] |
| mnv3_large KD-cf <- convnext_t_in1k | mnv3_large CE | -1.7 | [-5.3, +0.5] | 1/5 | -0.9 | [-6.2, +2.8] |
| mnv3_large KD-cf <- dinov2_vitb14 | mnv3_large CE | -0.4 | [-3.9, +2.5] | 3/5 | -0.5 | [-6.9, +3.3] |
| mnv3_small CE +bg | mnv3_small CE | +0.3 | [-2.7, +4.1] | 1/5 | +2.9 | [-2.2, +9.3] |
| mnv3_small KD-cf <- convnext_t_in1k | mnv3_small CE | -0.1 | [-3.0, +3.7] | 3/5 | +2.9 | [-1.5, +8.6] |
| mnv3_small KD-cf <- dinov2_vitb14 | mnv3_small CE | +0.3 | [-3.1, +3.7] | 2/5 | +2.8 | [-3.6, +7.9] |
| mnv3_small KD-cf <- dinov2_vitb14 +bg | mnv3_small CE +bg | -0.1 | [-3.3, +2.8] | 2/5 | -3.2 | [-8.5, +2.0] |
| mnv3_small KD-cf <- dinov2_vitb14 +bg | mnv3_small KD-cf <- dinov2_vitb14 | -0.1 | [-2.7, +3.5] | 3/5 | -3.1 | [-7.4, +4.0] |
| mnv3_small KD-insample <- convnext_t_in1k | mnv3_small CE | +0.5 | [-2.5, +4.2] | 3/5 | +3.8 | [-0.7, +10.2] |
| mnv3_small KD-cf <- convnext_t_in1k | mnv3_small KD-insample <- convnext_t_in1k | -0.6 | [-3.3, +2.4] | 2/5 | -1.0 | [-4.6, +2.5] |
| mnv3_small KD-insample <- dinov2_vitb14 | mnv3_small CE | -1.3 | [-4.2, +1.9] | 2/5 | +1.3 | [-2.8, +7.3] |
| mnv3_small KD-cf <- dinov2_vitb14 | mnv3_small KD-insample <- dinov2_vitb14 | +1.6 | [-2.0, +4.5] | 4/5 | +1.5 | [-6.2, +6.1] |
| teacher convnext_t_in1k | deit_tiny CE | -0.9 | [-4.3, +2.5] | 2/5 | -1.9 | [-4.4, +1.3] |
| teacher convnext_t_in1k | effnet_b0 CE | +0.9 | [-1.8, +3.9] | 3/5 | +2.2 | [-1.7, +7.8] |
| teacher convnext_t_in1k | mnv3_large CE | +0.6 | [-2.8, +3.5] | 3/5 | +2.5 | [-2.7, +6.2] |
| teacher convnext_t_in1k | mnv3_small CE | +2.1 | [-0.5, +5.6] | 3/5 | +5.5 | [+1.6, +11.5] |
| teacher dinov2_vitb14 | deit_tiny CE | +0.9 | [-2.0, +4.5] | 3/5 | -2.5 | [-5.9, +2.0] |
| teacher dinov2_vitb14 | effnet_b0 CE | +2.7 | [-0.0, +6.5] | 4/5 | +1.7 | [-2.1, +7.2] |
| teacher dinov2_vitb14 | mnv3_large CE | +2.4 | [-0.3, +5.5] | 4/5 | +1.9 | [-2.5, +5.7] |
| teacher dinov2_vitb14 | mnv3_small CE | +3.8 | [+1.4, +8.2] | 5/5 | +4.9 | [+0.7, +11.0] |

## Teacher targets on training crops

|                                          |   train_accuracy |   mean_max_prob |   mean_entropy_bits |   non_target_mass |
|:-----------------------------------------|-----------------:|----------------:|--------------------:|------------------:|
| ('convnext_t_in1k', 'cross-fitted', 1.0) |            0.887 |           0.795 |               1.005 |             0.25  |
| ('convnext_t_in1k', 'cross-fitted', 4.0) |            0.887 |           0.285 |               2.834 |             0.723 |
| ('convnext_t_in1k', 'in-sample', 1.0)    |            0.976 |           0.894 |               0.601 |             0.112 |
| ('convnext_t_in1k', 'in-sample', 4.0)    |            0.976 |           0.337 |               2.75  |             0.664 |
| ('dinov2_vitb14', 'cross-fitted', 1.0)   |            0.898 |           0.93  |               0.294 |             0.13  |
| ('dinov2_vitb14', 'cross-fitted', 2.0)   |            0.89  |           0.699 |               1.425 |             0.331 |
| ('dinov2_vitb14', 'cross-fitted', 4.0)   |            0.9   |           0.495 |               2.292 |             0.521 |
| ('dinov2_vitb14', 'in-sample', 1.0)      |            0.994 |           0.975 |               0.124 |             0.026 |
| ('dinov2_vitb14', 'in-sample', 2.0)      |            0.98  |           0.774 |               1.172 |             0.227 |
| ('dinov2_vitb14', 'in-sample', 4.0)      |            0.998 |           0.57  |               2.106 |             0.43  |

## Sultana (binary rotten vs fresh, 400 photos, no training on Sultana)

|                                                          |   auc_mean |   acc_at_0_5_mean |   acc_cv_threshold_mean |   rotten_called_fresh_mean |
|:---------------------------------------------------------|-----------:|------------------:|------------------------:|---------------------------:|
| ('deit_tiny CE', 'center')                               |      0.858 |             0.685 |                   0.807 |                      0.501 |
| ('deit_tiny CE', 'det1')                                 |      0.855 |             0.722 |                   0.802 |                      0.416 |
| ('deit_tiny CE', 'detmean')                              |      0.868 |             0.73  |                   0.804 |                      0.393 |
| ('deit_tiny CE', 'whole')                                |      0.882 |             0.658 |                   0.83  |                      0.584 |
| ('deit_tiny KD-cf <- convnext_t_in1k', 'center')         |      0.843 |             0.728 |                   0.769 |                      0.455 |
| ('deit_tiny KD-cf <- convnext_t_in1k', 'det1')           |      0.826 |             0.722 |                   0.77  |                      0.373 |
| ('deit_tiny KD-cf <- convnext_t_in1k', 'detmean')        |      0.836 |             0.736 |                   0.768 |                      0.321 |
| ('deit_tiny KD-cf <- convnext_t_in1k', 'whole')          |      0.884 |             0.662 |                   0.814 |                      0.639 |
| ('deit_tiny KD-cf <- dinov2_vitb14', 'center')           |      0.838 |             0.668 |                   0.784 |                      0.597 |
| ('deit_tiny KD-cf <- dinov2_vitb14', 'det1')             |      0.845 |             0.689 |                   0.798 |                      0.513 |
| ('deit_tiny KD-cf <- dinov2_vitb14', 'detmean')          |      0.854 |             0.709 |                   0.788 |                      0.458 |
| ('deit_tiny KD-cf <- dinov2_vitb14', 'whole')            |      0.871 |             0.594 |                   0.818 |                      0.775 |
| ('effnet_b0 CE', 'center')                               |      0.748 |             0.596 |                   0.712 |                      0.767 |
| ('effnet_b0 CE', 'det1')                                 |      0.717 |             0.626 |                   0.662 |                      0.615 |
| ('effnet_b0 CE', 'detmean')                              |      0.753 |             0.65  |                   0.692 |                      0.593 |
| ('effnet_b0 CE', 'whole')                                |      0.835 |             0.58  |                   0.776 |                      0.827 |
| ('effnet_b0 KD-cf <- convnext_t_in1k', 'center')         |      0.709 |             0.568 |                   0.658 |                      0.729 |
| ('effnet_b0 KD-cf <- convnext_t_in1k', 'det1')           |      0.645 |             0.609 |                   0.62  |                      0.574 |
| ('effnet_b0 KD-cf <- convnext_t_in1k', 'detmean')        |      0.684 |             0.624 |                   0.646 |                      0.547 |
| ('effnet_b0 KD-cf <- convnext_t_in1k', 'whole')          |      0.779 |             0.526 |                   0.732 |                      0.889 |
| ('effnet_b0 KD-cf <- dinov2_vitb14', 'center')           |      0.799 |             0.608 |                   0.729 |                      0.719 |
| ('effnet_b0 KD-cf <- dinov2_vitb14', 'det1')             |      0.733 |             0.585 |                   0.695 |                      0.723 |
| ('effnet_b0 KD-cf <- dinov2_vitb14', 'detmean')          |      0.767 |             0.605 |                   0.725 |                      0.691 |
| ('effnet_b0 KD-cf <- dinov2_vitb14', 'whole')            |      0.851 |             0.56  |                   0.798 |                      0.855 |
| ('mnv3_large CE', 'center')                              |      0.838 |             0.68  |                   0.758 |                      0.428 |
| ('mnv3_large CE', 'det1')                                |      0.756 |             0.637 |                   0.702 |                      0.503 |
| ('mnv3_large CE', 'detmean')                             |      0.775 |             0.658 |                   0.734 |                      0.449 |
| ('mnv3_large CE', 'whole')                               |      0.805 |             0.663 |                   0.738 |                      0.535 |
| ('mnv3_large KD-cf <- convnext_t_in1k', 'center')        |      0.708 |             0.556 |                   0.645 |                      0.844 |
| ('mnv3_large KD-cf <- convnext_t_in1k', 'det1')          |      0.679 |             0.568 |                   0.627 |                      0.722 |
| ('mnv3_large KD-cf <- convnext_t_in1k', 'detmean')       |      0.692 |             0.562 |                   0.652 |                      0.739 |
| ('mnv3_large KD-cf <- convnext_t_in1k', 'whole')         |      0.755 |             0.53  |                   0.69  |                      0.927 |
| ('mnv3_large KD-cf <- dinov2_vitb14', 'center')          |      0.765 |             0.624 |                   0.708 |                      0.67  |
| ('mnv3_large KD-cf <- dinov2_vitb14', 'det1')            |      0.712 |             0.558 |                   0.686 |                      0.761 |
| ('mnv3_large KD-cf <- dinov2_vitb14', 'detmean')         |      0.724 |             0.568 |                   0.695 |                      0.745 |
| ('mnv3_large KD-cf <- dinov2_vitb14', 'whole')           |      0.834 |             0.573 |                   0.765 |                      0.823 |
| ('mnv3_small CE', 'center')                              |      0.763 |             0.585 |                   0.718 |                      0.724 |
| ('mnv3_small CE', 'det1')                                |      0.576 |             0.521 |                   0.572 |                      0.838 |
| ('mnv3_small CE', 'detmean')                             |      0.648 |             0.537 |                   0.638 |                      0.824 |
| ('mnv3_small CE', 'whole')                               |      0.786 |             0.646 |                   0.743 |                      0.635 |
| ('mnv3_small CE +bg', 'center')                          |      0.835 |             0.723 |                   0.775 |                      0.449 |
| ('mnv3_small CE +bg', 'det1')                            |      0.655 |             0.589 |                   0.656 |                      0.642 |
| ('mnv3_small CE +bg', 'detmean')                         |      0.697 |             0.624 |                   0.662 |                      0.58  |
| ('mnv3_small CE +bg', 'whole')                           |      0.856 |             0.716 |                   0.798 |                      0.453 |
| ('mnv3_small KD-cf <- convnext_t_in1k', 'center')        |      0.815 |             0.635 |                   0.746 |                      0.608 |
| ('mnv3_small KD-cf <- convnext_t_in1k', 'det1')          |      0.564 |             0.506 |                   0.566 |                      0.855 |
| ('mnv3_small KD-cf <- convnext_t_in1k', 'detmean')       |      0.633 |             0.503 |                   0.631 |                      0.884 |
| ('mnv3_small KD-cf <- convnext_t_in1k', 'whole')         |      0.865 |             0.654 |                   0.802 |                      0.6   |
| ('mnv3_small KD-cf <- dinov2_vitb14', 'center')          |      0.887 |             0.658 |                   0.816 |                      0.645 |
| ('mnv3_small KD-cf <- dinov2_vitb14', 'det1')            |      0.704 |             0.564 |                   0.658 |                      0.752 |
| ('mnv3_small KD-cf <- dinov2_vitb14', 'detmean')         |      0.735 |             0.574 |                   0.68  |                      0.74  |
| ('mnv3_small KD-cf <- dinov2_vitb14', 'whole')           |      0.936 |             0.689 |                   0.87  |                      0.595 |
| ('mnv3_small KD-cf <- dinov2_vitb14 +bg', 'center')      |      0.818 |             0.71  |                   0.746 |                      0.42  |
| ('mnv3_small KD-cf <- dinov2_vitb14 +bg', 'det1')        |      0.685 |             0.604 |                   0.644 |                      0.574 |
| ('mnv3_small KD-cf <- dinov2_vitb14 +bg', 'detmean')     |      0.721 |             0.61  |                   0.676 |                      0.544 |
| ('mnv3_small KD-cf <- dinov2_vitb14 +bg', 'whole')       |      0.879 |             0.738 |                   0.818 |                      0.382 |
| ('mnv3_small KD-insample <- convnext_t_in1k', 'center')  |      0.766 |             0.6   |                   0.696 |                      0.725 |
| ('mnv3_small KD-insample <- convnext_t_in1k', 'det1')    |      0.601 |             0.516 |                   0.586 |                      0.815 |
| ('mnv3_small KD-insample <- convnext_t_in1k', 'detmean') |      0.641 |             0.525 |                   0.634 |                      0.814 |
| ('mnv3_small KD-insample <- convnext_t_in1k', 'whole')   |      0.838 |             0.617 |                   0.773 |                      0.728 |
| ('mnv3_small KD-insample <- dinov2_vitb14', 'center')    |      0.762 |             0.584 |                   0.71  |                      0.695 |
| ('mnv3_small KD-insample <- dinov2_vitb14', 'det1')      |      0.689 |             0.565 |                   0.648 |                      0.691 |
| ('mnv3_small KD-insample <- dinov2_vitb14', 'detmean')   |      0.733 |             0.581 |                   0.684 |                      0.674 |
| ('mnv3_small KD-insample <- dinov2_vitb14', 'whole')     |      0.874 |             0.565 |                   0.825 |                      0.826 |
| ('teacher convnext_t_in1k', 'center')                    |      0.744 |             0.53  |                   0.7   |                      0.862 |
| ('teacher convnext_t_in1k', 'det1')                      |      0.803 |             0.686 |                   0.78  |                      0.426 |
| ('teacher convnext_t_in1k', 'detmean')                   |      0.805 |             0.704 |                   0.761 |                      0.381 |
| ('teacher convnext_t_in1k', 'whole')                     |      0.852 |             0.508 |                   0.798 |                      0.975 |
| ('teacher dinov2_vitb14', 'center')                      |      0.895 |             0.777 |                   0.839 |                      0.402 |
| ('teacher dinov2_vitb14', 'det1')                        |      0.855 |             0.743 |                   0.796 |                      0.352 |
| ('teacher dinov2_vitb14', 'detmean')                     |      0.869 |             0.752 |                   0.788 |                      0.341 |
| ('teacher dinov2_vitb14', 'whole')                       |      0.92  |             0.765 |                   0.862 |                      0.43  |

## Background-swap probe (solid-background test crops)

| arm                                       |   crops |   f1_original |   f1_swapped_mean |   f1_swapped_worst | worst_color_mode   |   flip_rate |
|:------------------------------------------|--------:|--------------:|------------------:|-------------------:|:-------------------|------------:|
| deit_tiny CE                              |    68.4 |         0.777 |             0.773 |              0.702 | black              |       0.052 |
| deit_tiny KD-cf <- convnext_t_in1k        |    68.4 |         0.755 |             0.75  |              0.705 | white              |       0.04  |
| deit_tiny KD-cf <- dinov2_vitb14          |    68.4 |         0.766 |             0.759 |              0.707 | blue               |       0.032 |
| effnet_b0 CE                              |    68.4 |         0.711 |             0.675 |              0.586 | black              |       0.091 |
| effnet_b0 KD-cf <- convnext_t_in1k        |    68.4 |         0.729 |             0.7   |              0.615 | red                |       0.049 |
| effnet_b0 KD-cf <- dinov2_vitb14          |    68.4 |         0.708 |             0.708 |              0.634 | black              |       0.06  |
| mnv3_large CE                             |    68.4 |         0.745 |             0.629 |              0.567 | gray               |       0.108 |
| mnv3_large KD-cf <- convnext_t_in1k       |    68.4 |         0.714 |             0.674 |              0.614 | black              |       0.06  |
| mnv3_large KD-cf <- dinov2_vitb14         |    68.4 |         0.729 |             0.679 |              0.628 | gray               |       0.053 |
| mnv3_small CE                             |    68.4 |         0.65  |             0.649 |              0.556 | orange             |       0.118 |
| mnv3_small CE +bg                         |    68.4 |         0.724 |             0.725 |              0.63  | blue               |       0.078 |
| mnv3_small KD-cf <- convnext_t_in1k       |    68.4 |         0.713 |             0.669 |              0.578 | red                |       0.079 |
| mnv3_small KD-cf <- dinov2_vitb14         |    68.4 |         0.669 |             0.647 |              0.543 | red                |       0.08  |
| mnv3_small KD-cf <- dinov2_vitb14 +bg     |    68.4 |         0.723 |             0.726 |              0.636 | black              |       0.056 |
| mnv3_small KD-insample <- convnext_t_in1k |    68.4 |         0.678 |             0.633 |              0.544 | black              |       0.086 |
| mnv3_small KD-insample <- dinov2_vitb14   |    68.4 |         0.668 |             0.657 |              0.57  | black              |       0.084 |
| teacher convnext_t_in1k                   |    68.4 |         0.748 |             0.764 |              0.702 | black              |       0.063 |
| teacher dinov2_vitb14                     |    68.4 |         0.766 |             0.776 |              0.741 | red                |       0.041 |
