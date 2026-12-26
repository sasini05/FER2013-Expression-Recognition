# Project Evidence Log

**Module:** PUSL3123 - AI and Machine Learning\
**Assessment:** Assessment 2 - Report

This evidence log keeps a dated record of the main project decisions,
experiment settings and results. It is intended to make it easier to
check that the implementation, written report and demonstration video
all reflect the work that was carried out.

## Conventions used throughout the logy


  -----------------------------------------------------------------------
  Item                                Value
  ----------------------------------- -----------------------------------
  Classes (labels 0--6)               angry, disgust, fear, happy,
                                      neutral, sad, surprise

  Split                               StratifiedGroupKFold, 7 folds, seed
                                      42, groups = pixel hash; 24,608
                                      training and 4,101 validation
                                      images

  Split fingerprint                   `7dee3c10197f`, recorded by every
                                      reported run

  Normalisation                       Mean 0.508443, standard deviation
                                      0.254844 (training split only)

  Seeds                               42, 43, 44; results are reported as
                                      the mean ± sample standard
                                      deviation

  Main metric                         Validation macro-F1; accuracy is
                                      used as a secondary metric

  Test set                            File names were recorded, but the
                                      images were not opened until the
                                      final evaluation (E10)
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## E01 – Dataset inspection and validation split · 2026-12-17

The training folder contains 28,709 images. All of them are readable, and each image is 48×48 pixels in grayscale. Twelve images
were almost blank. The test folder contains 7,178 files; these were
listed, but the images were not opened at this stage.

The duplicate check found 2,271 images grouped into 1,035 sets of
identical pictures within the training folder. Thirty-nine of these
groups contained images with conflicting labels. No images were removed.
Instead, images belonging to the same group were kept together on the
same side of the training/validation split.

The class proportions were well balanced across the two parts of the
split: the largest difference was just 0.01 percentage points. Repeating
the split produced the same file assignments.

There is still a noticeable class imbalance in the dataset. The happy
class contains 7,215 images, while disgust contains only 436, a ratio of
16.5 : 1. The validation split contains 62 disgust images.

**Related files:** `splits/`, `results/tables/class_distribution.csv`,
`notebooks/01_data_exploration.ipynb`.

## E02 – Earlier version of the split (not used for the reported results)

The first version of the split excluded 703 images identified during the
duplicate check. On 2026-12-17, this approach was replaced with the
split described in E01. The updated split uses the supplied folders as
they were provided and does not open any test images.

All models were retrained using the updated split. The earlier version
has been retained in the Git history under the tag `v1-excluded-split`.

  Model (old split, validation)   Macro-F1
  ------------------------------- -----------------
  Baseline                        0.5274 ± 0.0023
  Augmentation                    0.5792
  Dropout                         0.5667
  Batch normalisation             0.5330
  Cosine schedule                 0.5317
  Class weights                   0.4997

The results showed a similar pattern on both splits: the same strategies
tended to provide the largest improvements.

## E03 – Rules for the ablation study · [date the rules were fixed]

The following rules were set before carrying out the ablation study:

1.  Main metric > validation macro-F1
2.  An experiment counts as a "clear improvement" only when its
    worst-performing seed scores higher than the best-performing
    baseline seed.
3.  The combined model includes every strategy that meets this
    definition of a clear improvement.
4.  The selected model is the trained configuration with the highest
    mean validation macro-F1.
5.  Each experiment runs for 40 epochs without early stopping. The
    checkpoint from the best epoch is retained.

## E04 – Baseline CNN · [date]


- The baseline model uses three convolutional blocks. Each block contains
a convolutional layer, ReLU activation and max-pooling, with 32, 64 and
128 filters across the three blocks. The output is passed to a fully
connected layer with 256 units.

- The model has 1,274,375 parameters. It is trained using cross-entropy
loss and the Adam optimiser, with a learning rate of 0.001 and a batch
size of 64. No regularisation is applied in this baseline.

  Validation metric   Baseline
  ------------------- -----------------
  Accuracy            0.5458 ± 0.0042
  Macro precision     0.5386 ± 0.0291
  Macro recall        0.5046 ± 0.0121
  Macro-F1            0.5138 ± 0.0011

- The validation loss reaches its lowest point around epochs 3--4. By the
final epoch, the difference between training and validation accuracy is
approximately 0.45, which indicates substantial overfitting.

- The model also struggles with several expressions. Fear has the lowest
F1-score (0.363), followed by sad (0.424) and angry (0.432). The most
common classification errors are fear being predicted as sad (19.7%),
neutral as sad (17.3%), and angry as sad (17.2%).


Related files: `results/tables/baseline_*`, notebook 03 Section 1.

## E05 – Ablation study E1–E7 · [date]

---------------------------------------------------------------------------
  Experiment     Change          Macro-F1       Difference     Clear
                                                               improvement
  -------------- --------------- -------------- -------------- --------------
  E3             Augmentation    0.5703 ±       +0.057         Yes
                 (flip,          0.0095                        
                 rotation,                                     
                 shift, zoom)                                  

  E2             Dropout 0.25 /  0.5545 ±       +0.041         Yes
                 0.5             0.0091                        

  E7             Two             0.5254 ±       +0.012         Yes
                 convolutions    0.0089                        
                 per block                                     

  E1             Batch           0.5241 ±       +0.010         No
                 normalisation   0.0098                        

  E5             Cosine          0.5224 ±       +0.009         Yes
                 learning-rate   0.0071                        
                 schedule                                      

  E6             Doubled filters 0.5210 ±       +0.007         Yes
                 (64/128/256)    0.0028                        

  E4             Balanced class  0.5127 ±       −0.001         No
                 weights         0.0083                        
  ---------------------------------------------------------------------------

**Decision (rule 3):** E2, E3, E5, E6 and E7 were selected for the
combined model because they met the study's definition of a clear
improvement.

**Limitation:** The baseline results varied very little between seeds,
with a standard deviation of 0.001. This means that even relatively
small changes could meet the clear-improvement rule, so the results need
to be interpreted with that limitation in mind.


Related Files: `results/tables/ablation_*`.

## E06 – Combined model and leave-one-out · 2026-12-17

 Configuration                          Macro-F1          Accuracy
  -------------------------------------- ----------------- ----------
  Without dropout (`final_no_dropout`)   0.6087 ± 0.0068   0.6445
  Without augmentation                   0.5765 ± 0.0103   0.6116
  Without cosine schedule                0.5298 ± 0.0076   0.6135
  All five changes (`final_model`)       0.5222 ± 0.0080   0.6172
  Without extra width                    0.5189 ± 0.0107   0.6111
  Without extra depth                    0.4873 ± 0.0159   0.5903

- The results suggest that using dropout and augmentation together caused
too much regularisation. In particular, performance on disgust and fear
dropped sharply whenever both techniques were included.

- One run, `final_no_width` with seed 42, was interrupted and had to be
restarted from epoch 1. Two Colab sessions were open at the same time
briefly, so all 18 run folders were checked using
`scripts/check_run_integrity.py`. Every run passed the integrity check.

**Decision (rule 4):** `final_no_dropout` achieved the best result at
this stage and was selected.

**Related files:** `results/tables/final_*`, `loo_*`, `selected_*`,
`baseline_vs_selected*`.

## E07 – VGG-style architecture: design and rules · 2026-12-18

**Reason for the new architecture.** The `final_no_dropout` model no
longer showed severe overfitting; the gap was around 0.06--0.09. This
suggested that model capacity had become a more important limitation.
Increasing depth had been the most useful capacity-related change in the
earlier experiments.

The earlier model also had 2.36 million of its 3.5 million parameters in
a single fully connected layer. In addition, the results from E06 showed
that combining dropout with augmentation caused over-regularisation.

**Architecture.** The new model follows a VGG-style design. It has four
blocks, each containing two 3×3 convolutional layers, with 64, 128, 256
and 512 filters across the blocks. Batch normalisation is used, followed
by global average pooling and one linear output layer. The model
contains 4,689,735 parameters.

  -----------------------------------------------------------------------
  Configuration                       Content
  ----------------------------------- -----------------------------------
  C0                                  Standard augmentation, AdamW
                                      (learning rate 0.001, weight decay
                                      0.01), cosine schedule with 3
                                      warm-up epochs, label smoothing
                                      0.1, 60 epochs

  C1                                  C0 + dropout 0.3 before the last
                                      layer

  C2                                  C0 + square-root class weights

  C3                                  C0 + brightness and contrast
                                      changes + random erasing
  -----------------------------------------------------------------------

**Rules fixed before training**

-   **A.** The best configuration is the one with the highest mean
    validation macro-F1 across the three seeds. A combination of C1--C3
    will only be trained if at least two of those configurations clearly
    outperform C0.
-   **B.** The new model can replace `final_no_dropout` only if its
    worst-performing seed scores higher than 0.6152, which was the best
    seed result for that model.
-   **C.** An inference option will only be used if it improves macro-F1
    by at least 0.005 over the single model and takes no more than 25 ms
    per face on the application laptop.
-   **D.** The confidence displayed by the application will use
    temperature scaling fitted on the validation set

## E08 – VGG-style models: results and selection · [date]

The four VGG-style configurations were compared using three seeds. Their
validation results are shown below.

  ---------------------------------------------------------------------------
  Configuration   Macro-F1 (3    Against        Accuracy       Macro-F1 of
                  seeds)         baseline                      the 3-seed
                                                               ensemble
  --------------- -------------- -------------- -------------- --------------
  **C3**          **0.6664 ±     +0.153         0.6841         0.6841
                  0.0065**                                     

  C0              0.6660 ±       +0.152         0.6841         0.6867
                  0.0036                                       

  C1              0.6657 ±       +0.152         0.6799         0.6876
                  0.0023                                       

  C2              0.6622 ±       +0.148         0.6791         0.6774
                  0.0052                                       
  ---------------------------------------------------------------------------

Different inference options were also considered for C3.

  -----------------------------------------------------------------------
  Option for C3     Macro-F1          ms per face       Allowed (rule C)
  ----------------- ----------------- ----------------- -----------------
  Single model      0.6664            --                --

  Single model +    0.6758            --                Yes, but the
  flip                                                  ensemble scores
                                                        higher

  **Ensemble of 3   **0.6841**        18.0              Yes
  seeds**                                               

  Ensemble + flip   0.6886            32.3              No
  -----------------------------------------------------------------------

**Decision.** Rule A selected C3. Its worst seed scored 0.6602, which is
above the 0.6152 threshold required by rule B. Under rule C, the
three-seed ensemble was selected. Since none of C1--C3 clearly
outperformed C0, no combined configuration was trained.

**Limitation.** C3, C0 and C1 performed almost equally on the validation
set. The differences between their scores were much smaller than the
variation between seeds. The ensembles of C0 and C1 also scored slightly
higher than the C3 ensemble. However, rule A compares the mean scores of
the individual models, so the selection was not changed after seeing the
ensemble results.

**Related files:** `results/tables/stage5c_*`, notebook 03 Section 4.

## E09 – Final model frozen · 2026-12-20

 --------------------------------------------------------------------------------------------------------
  Checkpoint                          SHA-256
  ----------------------------------- --------------------------------------------------------------------
  `c3_vggbn_robust_aug_seed42.pt`     `A0E3DCFBE3A592B1AD9D777A33A39B431626485C05276BEB2AC8F7DC53D7E6FD`

  `c3_vggbn_robust_aug_seed43.pt`     `9688232797773645A070422EA8CB138B528135219FAE35FFF831A1EA9B89100E`

  `c3_vggbn_robust_aug_seed44.pt`     `FC64FF4EAC642D1F1EC4371BF0BBBA1A6294C0AB809CC69A703EED7FE62C518C`
  --------------------------------------------------------------------------------------------------------

- The temperature value is 0.97. The frozen checkpoint files reproduce the
validation results: macro-F1 of 0.6841 and accuracy of 0.7010.

- A resize comparison was also carried out for the webcam application.
Faces were enlarged to 144×144 and then reduced again. OpenCV's
INTER_AREA produced predictions that agreed with the training resize in
94.5% of cases, compared with 88.3% for INTER_LINEAR. INTER_AREA was
therefore selected for the application.

**Related files:** `configs/deployment.yaml`,
`results/tables/frozen_model_resize_parity.csv`; Git tag
`v3-final-model`.

## E10 – Test evaluation, run once · 2026-12-20

The final test evaluation plan was agreed before the test images were
used. It covered the baseline across three seeds, each C3 seed and the
three-seed ensemble. The analysis also included 95% bootstrap confidence
intervals using 2,000 resamples, an exact McNemar test, calibration,
exact and near-duplicate checks between the test and training folders,
and robustness tests using altered images.

The test results were not used to make further changes to the model.

  -----------------------------------------------------------------------
  Model                   Accuracy                Macro-F1
  ----------------------- ----------------------- -----------------------
  Baseline (3 seeds)      0.5634 ± 0.0028         0.5393 ± 0.0011

  C3, single models (3    0.6997 ± 0.0019         0.6859 ± 0.0104
  seeds)                                          

  **Final model           **0.7183** \[0.7073,    **0.7094** \[0.6940,
  (ensemble)**            0.7290\]                0.7230\]
  -----------------------------------------------------------------------

Compared with the baseline (seed 43), the final ensemble improved
accuracy by 0.152 \[0.140, 0.163\] and macro-F1 by 0.171 \[0.156,
0.187\]. The McNemar test recorded 446 against 1,538 images, with p ≈ 5
× 10⁻¹⁴⁰.

The expected calibration error (ECE) was 0.0215 before temperature
scaling and 0.0203 afterwards. Of the incorrect predictions, 14.3% were
made with a confidence of at least 0.80.

The duplicate check found 568 test images (7.9%) that were exact copies
of training images. Twenty-eight of those images had a different label.
When these duplicates were excluded, the final model scored 0.7006 /
0.6798, while the baseline scored 0.5390 / 0.4910.

Recall also varied across the seven classes. Happy had the highest
recall at 0.90, followed by surprise (0.84), neutral (0.71), disgust
(0.68), angry (0.66), sad (0.62) and fear (0.49). The most frequent
errors by rate were fear being predicted as sad (19%), disgust as angry
(19%), and sad as neutral (17%).

The models were also tested on altered images to check how well they
handled changes in image quality and appearance.

  ----------------------------------------------------------------------------
  Macro-F1   Clean      Dark       Bright     Low        Blur       Covered
  on altered                                  contrast              
  test                                                              
  images                                                            
  ---------- ---------- ---------- ---------- ---------- ---------- ----------
  C0         0.701      0.676      0.626      0.673      0.400      0.374
  ensemble                                                          

  C3         0.709      0.707      0.688      0.691      0.470      0.568
  ensemble                                                          
  (final)                                                           
  ----------------------------------------------------------------------------

**Related files:** `results/test_evaluation.json`,
`results/tables/test_*`, notebook 03 Section 6.

## E11 -- Webcam application · 2026-12-20 to 2026-12-23

**Uncertain threshold.** The application uses an "Uncertain" label when
the model's confidence is below a selected threshold. The threshold was
chosen by checking values from 0.30 to 0.95 in steps of 0.05, then
selecting the lowest value at which at least 80% of the displayed labels
were correct on the validation set.

The selected threshold was **0.55**. At this setting, the application
displays labels for 73.3% of validation faces, and 80.3% of those
displayed labels are correct.

**Setup check.** The application was checked on Windows 11 with Python
3.12.10, PyTorch 2.15.0 and OpenCV 4.14.0. The checkpoints passed
verification, and the measured inference time was 37.2 ms per face.

**Performance changes.** To improve the application's speed, face
detection was changed to run on every second frame. Predictions are now
smoothed over 0.5 seconds instead of using a fixed window of 8 frames,
and the number of CPU threads can be configured. An optional YuNet
detector was also added, while OpenCV's Haar cascade remains the
default. These changes did not affect the model, preprocessing steps or
confidence threshold.

The following results were recorded on a Lenovo T470 with a face in view
on 2026-12-23.

  -----------------------------------------------------------------------
  Setting (Lenovo T470,   Mean FPS                Minimum FPS
  face in view,                                   
  2026-12-23)                                     
  ----------------------- ----------------------- -----------------------
  Detection on every      11.9                    8.8
  frame, 8-frame                                  
  smoothing (run 1)                               

  Same setting (run 2)    11.9                    9.0

  **Detection on every    **14.1**                10.4
  second frame, 0.5 s                             
  smoothing**                                     

  Same, with 4 threads    14.1                    11.4
  -----------------------------------------------------------------------

**Decision:** Detection will run on every second frame, with predictions
smoothed over 0.5 seconds. This setting increased the frame rate by 18%.
PyTorch's default number of threads will be retained.

## E12 -- Component analysis of the final model: rules · \[date the rules were written down\]

**Purpose.** C3 includes several changes compared with the baseline.
This component analysis was designed to investigate how much each change
contributes to the final model's performance.

Two types of experiments were planned:

-   **Part A** adds one C3 component at a time to the baseline while
    keeping the other baseline settings unchanged. This introduces
    experiments E8--E13. E1, E3, E5 and E7 are also included again for
    comparison.
-   **Part B** removes one component at a time from C3 while keeping the
    remaining C3 settings unchanged. C0 represents C3 without robust
    augmentation.

Only validation data is used for this analysis, with seeds 42, 43 and
44. The test set is not evaluated again.

**Rules**

1.  Part A follows the same definition of a clear improvement used in
    E03.
2.  A component is considered to contribute if the worst seed for C3
    performs better than the best seed for the version without that
    component.
3.  C3 remains the final model unless a Part B configuration clearly
    outperforms it.

## E13 -- Component analysis: results · 2026-12-24

All runs passed the integrity checks: 30 out of 30 `e*` runs and 27 out
of 27 `c3_*` runs.

**Part A -- one component added to the baseline (0.5138 ± 0.0011)**

  Experiment   Component                      Macro-F1          Difference   Clear improvement
  ------------ ------------------------------ ----------------- ------------ -------------------
  E3           Standard augmentation          0.5703 ± 0.0095   +0.057       Yes
  E11          Robust augmentation            0.5636 ± 0.0028   +0.050       Yes
  E13          60 epochs                      0.5256 ± 0.0052   +0.012       Yes
  E7           Two convolutions per block     0.5254 ± 0.0089   +0.012       Yes
  E1           Batch normalisation            0.5241 ± 0.0098   +0.010       No
  E5           Cosine schedule                0.5224 ± 0.0071   +0.009       Yes
  E9           AdamW with weight decay 0.01   0.5223 ± 0.0046   +0.009       Yes
  E12          Four blocks, 64--512 filters   0.5210 ± 0.0100   +0.007       No
  E10          Label smoothing 0.1            0.5118 ± 0.0024   −0.002       No
  E8           Global average pooling         0.5008 ± 0.0074   −0.013       No

**Part B -- one component removed from C3 (0.6664; seeds 0.6658, 0.6731,
0.6602)**

  -----------------------------------------------------------------------------
  Removed         Macro-F1       Seed range       Difference     Contributes
  --------------- -------------- ---------------- -------------- --------------
  Network size (3 0.6125         0.6079--0.6150   −0.054         Yes
  blocks, 32--128                                                
  filters)                                                       

  Depth (1        0.6291         0.6256--0.6333   −0.037         Yes
  convolution per                                                
  block)                                                         

  Batch           0.6362         0.6288--0.6419   −0.030         Yes
  normalisation                                                  

  Cosine schedule 0.6570         0.6535--0.6602   −0.009         No (tie)
  and warm-up                                                    

  60 epochs (40   0.6591         0.6512--0.6659   −0.007         No
  instead)                                                       

  Global average  0.6597         0.6485--0.6655   −0.007         No
  pooling (FC-256                                                
  instead)                                                       

  Label smoothing 0.6609         0.6576--0.6654   −0.006         No

  Robust          0.6659         0.6622--0.6693   −0.0004        No
  augmentation                                                   
  (C0)                                                           

  Weight decay    0.6701         0.6684--0.6713   +0.004         No
  (Adam instead                                                  
  of AdamW)                                                      
  -----------------------------------------------------------------------------

**Decision (rule 3):** None of the Part B configurations clearly
outperformed C3. The closest result came from removing weight decay, but
its worst seed was 0.6684, compared with C3's best seed of 0.6731. C3
therefore remains the final model. No model was frozen or evaluated on
the test set again.

**Main findings**

-   Network size, depth and batch normalisation account for most of C3's
    improvement. Batch normalisation and the larger network did not
    produce clear improvements when added individually to the smaller
    baseline, which suggests that their benefits are more apparent when
    they are used together.
-   The other components changed macro-F1 by less than 0.01. With only
    three seeds, these small differences cannot be clearly distinguished
    from normal variation between runs.
-   Robust augmentation did not improve performance on clean validation
    images. Its main benefit was better robustness to altered images, as
    shown in E10.

**Related files:** `results/tables/stage5d_*`, notebook 03 Section 5.

## E14 -- Speed of the app on each laptop · \[date\]

This section is intended to record how the webcam application performs
on each laptop. The fields should be completed after the relevant checks
have been carried out.

  -------------------------------------------------------------------------------
  Member     Laptop and Operating   Fastest    Model, ms  Detection,   Check
             CPU cores  system      threads    per face   ms per frame 
  ---------- ---------- ----------- ---------- ---------- ------------ ----------
  Sasini     \[ \]      \[ \]       \[ \]      \[ \]      \[ \]        \[ \]

  Hesara     \[ \]      \[ \]       \[ \]      \[ \]      \[ \]        \[ \]

  Visha      \[ \]      \[ \]       \[ \]      \[ \]      \[ \]        \[ \]

  Ishika     \[ \]      \[ \]       \[ \]      \[ \]      \[ \]        \[ \]
  -------------------------------------------------------------------------------

**File:** `results/tables/app_speed.csv`.

## E15 -- Live tests: plan · \[date, before the first trial\]

The live test plan involves four testers, with each person testing the
application on themselves after giving consent. No images will be
stored.

The main test conditions are `good_light` and `dim`. If suitable,
additional conditions can include `glasses`, `head_turn` and `far`.

Each tester will try all seven expressions three times under each
condition. Each expression should be held for approximately two seconds.
Every result must be recorded, whether the prediction is correct or
incorrect. If the application does not detect a face, that should be
counted manually.

The application must use its default settings during these trials. The
results will be recorded for evaluation only and will not be used to
change the model, confidence threshold or application.

## E16 -- Live tests: results · \[date\]

Complete the tables below after carrying out the live tests.

  Item                            Result
  ------------------------------- ---------
  Trials / testers / conditions   \[ \]
  Mean FPS (minimum)              \[ \]
  Top prediction correct          \[ \] %
  Shown labels correct            \[ \] %
  "Uncertain"                     \[ \] %

  --------------------------------------------------------------------------
  Expression     Trials         Correct        Uncertain      Most common
                                                              wrong
                                                              prediction
  -------------- -------------- -------------- -------------- --------------
  Angry          \[ \]          \[ \]          \[ \]          \[ \]

  Disgust        \[ \]          \[ \]          \[ \]          \[ \]

  Fear           \[ \]          \[ \]          \[ \]          \[ \]

  Happy          \[ \]          \[ \]          \[ \]          \[ \]

  Neutral        \[ \]          \[ \]          \[ \]          \[ \]

  Sad            \[ \]          \[ \]          \[ \]          \[ \]

  Surprise       \[ \]          \[ \]          \[ \]          \[ \]
  --------------------------------------------------------------------------

  Condition                Trials   Correct   Faces not detected
  ------------------------ -------- --------- --------------------
  `good_light`             \[ \]    \[ \]     \[ \]
  `dim`                    \[ \]    \[ \]     \[ \]
  \[optional condition\]   \[ \]    \[ \]     \[ \]

**Related files:** `results/live_tests/`, `results/tables/live_test_*`,
`results/figures/live_test_confusion.png`.
