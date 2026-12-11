
# Progress Log

## 9–13 November 2026

Updated on 12 November.

- Completed the first EDA iteration, awaiting teacher feedback.
- Analysed the OpenEarthMap dataset, identifying 2,687 valid image-mask pairs and missing data.
- Explored class distributions, geographical representation and image-mask consistency.
- Identified class imbalance, especially for Bareland and Water, and planned to ignore Unknown pixels during training and evaluation.
- Documented the main findings and decisions to guide preprocessing and modelling.
- Set up the GitHub repository and established the project timeline.

### Next Steps

- Improve the EDA based on teacher feedback and complete data validation.
- Prepare geographical splits and preprocessing.
- Develop and evaluate the first CNN baseline.

## 16–20 November 2026

Updated on 18 November.

- Reviewed preprocessing validation for 2,687 image-mask pairs across 75 regions, including readability, dimensions, RGB channels and mask label IDs.
- Confirmed that the recorded duplicate checks found no exact duplicate images or pairs.
- Verified the saved geographical splits: 1,942 training pairs, 275 validation pairs and 470 test pairs, with no region overlap and all eight classes represented in each split.
- Prepared resizing to 512 × 512 pixels, image scaling to 0–1 and label conversion from 1–8 to 0–7, with Unknown pixels marked as 255.
- Validated the reusable preprocessing function and one PyTorch DataLoader batch from each split, checking shapes, data types and values.
- Researched and compared segmentation models, selecting standard U-Net as the starting baseline, followed by pretrained ResNet34 U-Net and DeepLabV3+, with EfficientNet-B4 considered if time and resources allow.
- Identified remaining documentation and experiment-planning tasks, including recording preprocessing decisions and defining fair model comparisons.

### Next Steps

- Define the experiment settings and evaluation protocol, keeping the geographical test split fixed.
- Complete targeted preprocessing and metric checks, and verify the environment and available hardware before modelling.
- Develop the U-Net baseline, check a forward/backward pass and test whether it can overfit one or two training pairs before full training.

## 16–20 November 2026 

Updated on 29 November.

- Designed the first U-Net architecture and prepared for baseline development.

## 23–27 November 2026

Updated on 29 November.

- Built a lightweight U-Net baseline. Reduced the initial channels from 64 to 16 and image size from 512 × 512 to 256 × 256 due to limited computing resources.
- Prepared dependencies and setup notes for another Windows PC. Used GPU resources for training.
- Tested different training settings and learning rates. Added Weighted Cross-Entropy to address class imbalance.
- Added Early Stopping and saved model checkpoints.
- Evaluated the baseline using mIoU, Dice Score, Precision and Recall. Reached a best validation mIoU of 30.81%.
- Analysed training and validation curves for signs of underfitting and overfitting.
- Reviewed the confusion matrix, class prediction imbalance and visual errors. Investigated performance across validation regions.
- Identified possible improvements. Kept the test split out of evaluation and model tuning.

## 28–29 November 2026

Updated on 29 November.

- Completed the ML Design Document for Iteration 0. Updated the system pipeline and model architecture documentation.
- Completed the Improvement and Optimization Plan.
- Added the preprocessing, baseline implementation and baseline evaluation notebooks to the portfolio. Linked the work to the relevant Learning Outcomes.

### Next Steps

- Create a specialized ML Optimization Skill for Codex.
- Make input resolution and model architecture configurable. Create reusable training and validation functions.
- Use Optuna to tune hyperparameters, with conservative pruning to stop weak trials.
- Support Weighted Cross-Entropy alone and combined with Dice Loss.
- Add Mixed Precision. Run optimization experiments within about two GPU hours, including final training.
- Compare the optimized baseline with the original baseline.
- Prepare for Iteration 1 using a pretrained ResNet34 encoder.

### Progress Update

Updated on 30 November.

- Completed the ML Optimization Skill for Codex on 29 November. Added guidance for Optuna, loss functions and GPU use.

The other next steps above remain planned.

## 30 November–3 December 2026

Updated on 2 December.

### Baseline Optimization

- Started baseline optimization on 30 November. Used Optuna to compare different training settings.
- Selected the best configuration from the search and trained the optimized U-Net baseline.
- Compared both models on validation data. Improved mIoU from 30.81% to 40.32% and macro Dice from 45.13% to 56.63%.
- Changed several settings together, so the improvement cannot be attributed to a single hyperparameter.

### 2 December – Optimized Baseline Evaluation

- Created a new evaluation notebook and loaded and inspected the saved optimization results.
- Analysed training and validation learning curves to understand learning progress and score fluctuations.
- Investigated possible overfitting and whether Early Stopping ended training too soon. Severe overfitting has not been confirmed.
- Compared the original and optimized baseline results, including per-class performance and confusion matrices.
- Identified improvements, especially in Bareland and Road, and remaining classification problems, including missed Water pixels and confusion between classes.
- Identified possible future improvements: increased Early Stopping patience, a learning rate scheduler and higher image resolution. These changes have not been tested yet.

## 4 December 2026

Updated on 4 December.

- Continued and completed the optimized baseline evaluation notebook, including its final conclusion.
- Loaded the best optimized U-Net checkpoint from epoch 29 of the final_60_epochs run. Evaluated the same checkpoint on training and validation data for a fair comparison.
- Compared mIoU, Dice Score and confusion matrices. Training mIoU was 44.17% and validation mIoU was 40.32%; Dice Score was 60.11% and 56.63%, respectively.
- Investigated possible overfitting and underfitting. Found insufficient evidence of severe overfitting, while some classes remained difficult to classify.
- Evaluated all 11 validation regions. Performance differed between geographical regions, with Pisco achieving the highest regional mIoU and Western the lowest.
- Reviewed selected images from Pisco, Western, Maputo and Soriano. Visualized input images, ground truth masks, predictions and pixel-level error maps.
- Identified difficulties with small objects, object boundaries and confusion between land-cover classes.
- Kept the test dataset separate from evaluation and model selection.

### Next Steps

- Investigate increased Early Stopping patience.
- Investigate a learning rate scheduler.
- Investigate higher image resolution.
- Compare these changes through separate experiments.
- Select the final U-Net baseline configuration.
- Continue with more advanced encoders and investigate transfer learning.

## 5–6 December 2026

Updated on 8 December.

- Created the Visual Feature Dictionary and Visual Feature Atlas. Compared colour, texture, shape, spatial patterns, boundaries and context across the eight land-cover classes.
- Used these observations to prepare grayscale, Gaussian blur and context masking experiments. Started the Explainable AI notebook on 6 December.
- Updated the Improvement and Optimization Plan to prioritise prediction error analysis and Explainable AI.
- Brought together potential improvements and alternative architectures into a development roadmap. Higher-resolution experiments, further model training, transfer learning and new architectures remain planned for the next development phase.

## 7–13 December 2026

Updated on 8 December.

### 7 December – Explainable AI

- Completed the Explainable AI investigation using the saved optimized U-Net checkpoint and validation data.
- Tested grayscale perturbation to investigate sensitivity to colour. Validation mIoU decreased from 40.32% to 27.51%, with Tree and Rangeland showing the largest IoU drops.
- Tested Gaussian blur at different strengths to investigate sensitivity to spatial detail. Performance decreased as blur increased, with Building and Tree particularly affected by the mildest blur.
- Tested context masking while keeping the central 64 × 64 pixels unchanged. Removing the surrounding context reduced mIoU in this central area from 40.50% to 29.08%.
- Compared per-class sensitivity to colour, spatial detail and contextual information. Water was sensitive to all three perturbations, while Road was particularly affected by context removal.
- Documented the experiment limitations. The perturbations have different strengths and change several visual characteristics at once, so the results show model sensitivity rather than proving which individual features the model uses.

### 8 December – TICT Quick Scan

- Completed the TICT Quick Scan and investigated ethical risks, including possible misuse for surveillance and monitoring private properties.
- Identified urban planners, researchers and local authorities as potential stakeholders. Considered how documentation and notebook explanations help make the project transparent.
- Reviewed geographical bias, class imbalance, image quality and information lost through resizing.
- Considered computational efficiency, the environmental impact of resource use and the role of Early Stopping in reducing unnecessary training. Energy consumption has not been measured.

### Next Steps

- Update the Improvement Plan with the XAI findings and their limitations.
- Obtain and document teacher feedback.
- Complete the Learning Reflection.
- Finalise portfolio evidence and documentation.
- Review the Learning Outcomes and check how the evidence supports them.
- Prepare the final submission.
