# Exploratory Data Analysis Report
## Real vs. AI-Generated Image Classification Dataset

**Version 1.0**
Prepared for: Model Training and Feature Engineering

---

## Table of Contents

1. [Overview](#1-overview)
2. [Dataset Composition](#2-dataset-composition)
3. [Image Geometry and Resolution](#3-image-geometry-and-resolution)
4. [File Size and Compression](#4-file-size-and-compression)
5. [Pixel Intensity Statistics](#5-pixel-intensity-statistics)
6. [Brightness by Semantic Category](#6-brightness-by-semantic-category)
7. [Data Quality Assessment](#7-data-quality-assessment)
8. [Leakage Risks](#8-leakage-risks)
9. [Preprocessing and Feature Engineering](#9-preprocessing-and-feature-engineering)
10. [Summary of Findings](#10-summary-of-findings)

---

## 1. Overview

This report documents the findings from an exploratory data analysis (EDA) conducted on a dataset of 1,000 images intended for a binary image classification task. The goal is to distinguish real photographs from AI-generated images. The analysis covers dataset composition, image geometry, file properties, pixel statistics, and per-category behavior. All findings are presented with direct relevance to downstream model training and feature engineering decisions.

---

## 2. Dataset Composition

### 2.1 Class Distribution

The dataset contains 1,000 images split evenly between two classes.

| Class | Count | Percentage |
|---|---|---|
| Real | 500 | 50% |
| AI-Generated | 500 | 50% |
| **Total** | **1,000** | **100%** |

The dataset is perfectly class-balanced. Accuracy is a valid primary metric and no class weighting or resampling is required. Precision and recall comparisons between classes will reflect actual discriminative performance rather than class frequency effects.

### 2.2 Semantic Category Distribution

The dataset is organized into five semantic categories, each perfectly balanced across classes.

| Category | Total | Real | AI-Generated |
|---|---|---|---|
| People | 200 | 100 | 100 |
| Animals | 200 | 100 | 100 |
| Buildings | 200 | 100 | 100 |
| Landscapes | 200 | 100 | 100 |
| Objects | 200 | 100 | 100 |

Each category contributes equally to both classes. The classifier cannot exploit category frequency differences. However, semantic category remains a confounder for brightness and resolution, as documented in later sections. Category-stratified train/val/test splits are required.

### 2.3 File Format Distribution

| Format | Count | Percentage |
|---|---|---|
| JPG / JPEG | 800 | 80% |
| PNG | 200 | 20% |

80% of images are JPG and 20% are PNG. The distribution itself is not problematic, but the relationship between file format and class label needs to be verified. If PNG images are concentrated in one class, the model may learn to distinguish compression artifacts rather than visual content. A cross-tabulation of extension vs. class label must be done before training begins.

PNG images in this dataset have a median file size above 1,200 KB. JPG images have a median under 300 KB with outliers reaching up to 3,000 KB. These size differences are driven partly by format and partly by resolution differences across classes.

### 2.4 Color Space

All 1,000 images are in RGB color mode. There are no grayscale, CMYK, or RGBA images. No filtering or channel-handling preprocessing is needed for color space consistency. The input pipeline can assume a uniform three-channel (H x W x 3) tensor for all samples.

---

## 3. Image Geometry and Resolution

### 3.1 Megapixel Distribution

This is the most important finding in the EDA. The two classes differ substantially in image resolution.

| Class | Typical Megapixels | Notes |
|---|---|---|
| Real | 4.5 – 5.5 MP | Range approx. 2 – 7 MP; broad and varied |
| AI-Generated | 0.3 – 1.0 MP | Discrete peaks; mostly below 1.2 MP; outliers in Buildings up to 11 MP |

Real images are consistently larger in resolution. AI images cluster at standard generation resolutions: 512 px, 768 px, and 1024 px. Class membership is partially predictable from image dimensions alone, with no reference to visual content. If images are fed into a model at their original resolution or with size-preserving padding, the model has access to resolution as a feature. Resizing all images to a fixed dimension before training is mandatory.

One exception is the Buildings category, where some AI images reach up to 11 MP, likely due to post-processing or upscaling applied to a subset of AI architectural images.

### 3.2 Width Distribution

| Class | Common Widths | Interpretation |
|---|---|---|
| Real | ~1920 px (dominant) | Consistent with smartphone or DSLR exports |
| AI-Generated | 512, 768, 1024 px | Typical outputs from image generation pipelines |

Real images are concentrated at approximately 1920 px in width across all five categories, with very low variance. This uniformity is not typical of naturally collected photography and suggests the real images were preprocessed or sourced from a curated collection. This means the real class does not represent the full variability of real-world photography — a relevant dataset limitation.

AI images show more variability in width, especially in the Buildings category (300 px to 2800 px), which suggests AI building images came from multiple different generation pipelines.

### 3.3 Height Distribution by Category

| Category | Real Height | AI Height |
|---|---|---|
| People | ~2600 px | ~1024 px |
| Animals | Large, varied | ~1024 px |
| Buildings | Large, varied | 200 – 4000 px (wide spread) |
| Landscapes | Large, highly variable | ~512 px |
| Objects | Large, varied | ~768 px |

Real images have substantially larger heights across all categories. AI images are tightly concentrated at generation-specific values. The Landscapes category shows the starkest separation — AI landscapes are almost entirely at 512 px while real landscapes span a wide range. The Buildings category is the most anomalous, with AI images ranging from 200 px to over 4,000 px.

### 3.4 Aspect Ratio

| Class | Dominant Aspect Ratio | Distribution |
|---|---|---|
| AI-Generated | ~1.0 (square) | Narrow peak; secondary peak at 1.33 (4:3) |
| Real | ~0.66 (portrait) and ~1.5 (landscape) | Multi-modal; reflects photographic variation |

AI images are predominantly square because most generation pipelines default to square outputs. Real images show a mix of portrait and landscape orientations, consistent with how photographs are taken. The Buildings category stands out: some AI building images have aspect ratios approaching 2.8, indicating panoramic or widescreen generation formats.

Aspect ratio is a strong proxy for class membership. Resizing all images to a fixed square dimension removes this signal from the input.

### 3.5 Width vs. Height Relationship

A scatter analysis of width vs. height confirms the structural separation between classes. Real images form a near-vertical band at approximately 1920 px in width with heights varying, consistent with a fixed-width preprocessing pipeline. AI images occupy multiple discrete resolution clusters (512x512, 768x768, 1024x1024, 1280x720, and others). AI images also show a positive linear width-height relationship, expected because generation pipelines preserve chosen aspect ratios.

A classifier using only width, height, megapixels, and aspect ratio as features would likely achieve well-above-chance accuracy on this dataset. Running this as a baseline experiment before main model training is strongly recommended to quantify the degree of structural leakage.

---

## 4. File Size and Compression

### 4.1 Overall Distribution

The global file size distribution is right-skewed, with the majority of images under 200 KB and a tail reaching up to approximately 3,000 KB. This skew is driven by the combination of JPG and PNG formats alongside resolution differences between classes.

### 4.2 File Size by Class

| Class | IQR (approx.) | Notes |
|---|---|---|
| Real | 300 – 700 KB | Consistent range; many high-value outliers |
| AI-Generated | Highly variable by category | Described in detail below |

### 4.3 File Size by Category

| Category | AI File Size Pattern | Interpretation |
|---|---|---|
| People & Animals | High; tightly clustered | High-fidelity outputs; likely face-specialized generators |
| Buildings & Landscapes | Very low (0–100 KB); with large outliers | Heavily compressed or low-resolution outputs; possibly web-scraped |
| Objects | Low to moderate | Mixed sources; moderate compression |

The variation in AI file sizes across categories indicates the use of multiple generation systems with different quality and compression settings. People and animal AI images are substantially larger than landscape and building AI images. This is consistent with face-oriented generators producing high-resolution outputs while scene generators prioritize efficiency.

### 4.4 File Size by Extension

| Extension | Median File Size | Notes |
|---|---|---|
| PNG | > 1,200 KB | Lossless; large and consistent |
| JPG | < 300 KB (median) | Low median; long tail of outliers up to 3,000 KB |

PNG images are uniformly large due to lossless compression. JPG images are smaller on average but with a long right tail from high-resolution real images. If PNG images are class-skewed, their consistently larger size becomes an indirect leakage signal through file size. This must be verified.

---

## 5. Pixel Intensity Statistics

### 5.1 Mean Pixel Intensity

Both classes have roughly normal distributions of per-image mean intensity, centered between 100 and 150 on the 0–255 scale. Real images show wider variance. AI images are slightly more constrained. No extreme global bias toward dark or bright images exists at the class level, though category-specific analysis reveals exceptions.

### 5.2 Standard Deviation of Pixel Intensity (Contrast)

| Class | Median Std Dev | Interpretation |
|---|---|---|
| Real | ~55–60 | Higher contrast; more texture and edge variation |
| AI-Generated | ~45–50 | Lower contrast; consistent with generative model smoothing |

Real images consistently show higher pixel intensity standard deviation. This reflects a known behavior of generative models: they tend to blend pixel values in ways that reduce local contrast and texture sharpness compared to real photographs. This contrast difference is a potentially useful discriminative signal and suggests that texture-sensitive approaches — such as frequency-domain features or local texture descriptors — may contribute to model performance.

### 5.3 Minimum Pixel Intensity

Both classes spike at a minimum value of 0 (pure black), meaning most images contain at least one pure black pixel. However, the upper quartile for AI image minimum values is noticeably higher. Some AI images never reach pure black, indicating a raised black floor — these images do not use the full dynamic range. This is a subtle artifact of certain generative architectures that apply tone mapping or brightness adjustments during output generation.

### 5.4 Maximum Pixel Intensity

Both classes show a ceiling spike at 255 (pure white). Combined with the floor behavior above, this confirms pixel value clipping at both boundaries. Normalization before training is mandatory. Either scale to [0, 1] float range or apply Z-score standardization using channel-wise statistics. Training on raw integer pixel values without normalization will produce unstable gradients due to this boundary clipping.

---

## 6. Brightness by Semantic Category

Brightness analysis at the category level reveals systematic differences between the two classes that vary in direction depending on the category. These are biases introduced by the specific generative models used, not by the content itself.

| Category | Observation | Risk |
|---|---|---|
| People | Real and AI are similar; real has wider distribution with dark outliers | Low |
| Animals | Minor spread differences; classes track closely | Low |
| Buildings | AI is significantly brighter than real | Medium |
| Landscapes | AI is significantly brighter than real | Medium |
| Objects | Real is much brighter (median >200); AI is darker (median ~130) — direction is inverted | High |

Two patterns are worth noting. For buildings and landscapes, AI images are consistently brighter, reflecting a tendency in generative models to produce well-lit, idealized scenes. For objects, the relationship is the opposite — real object images are brighter than AI ones. This inversion means brightness is not a reliable global class feature. A model that learns a single global brightness rule will make systematic errors on object images.

Brightness-based features, if used, must be conditioned on category, or the model must see enough training examples per category to learn the per-category distributions. Per-image brightness normalization such as histogram equalization can reduce the model's ability to rely on these category-specific brightness signals.

---

## 7. Data Quality Assessment

### 7.1 Strengths

- Class balance is perfect (500 per class).
- Category balance is perfect (200 per category; 100 per class per category).
- Cross-class, cross-category stratification is complete with no imbalances at any combination.
- Color space is uniform across all samples (RGB only).
- Semantic diversity is good, covering people, animals, buildings, landscapes, and objects.
- Multiple AI generation resolutions are represented, reducing the risk of learning one specific generator's fingerprint.

### 7.2 Concerns

- Strong resolution-class correlation: image size alone partially separates the classes. This is the highest-severity concern in the dataset.
- Real images have near-uniform width (~1920 px), suggesting preprocessing rather than natural collection. The real class does not represent the full variability of real-world photographs.
- File format distribution (80% JPG, 20% PNG) is not verified against class labels. If format is class-skewed, compression artifacts become a leakage channel.
- Category-specific brightness biases exist, particularly for buildings, landscapes, and objects.
- AI image file sizes vary significantly by category, pointing to multiple generation pipelines and adding intra-class variance.
- The Buildings category is the most anomalous across resolution, file size, aspect ratio, and height. This category may be harder to classify consistently than others.

---

## 8. Leakage Risks

| Risk | Severity | Source | Action |
|---|---|---|---|
| Resolution / megapixel leakage | High | Real ~5 MP vs AI ~0.5 MP | Resize all images to a fixed dimension before training |
| Aspect ratio leakage | High | AI images are square; real are rectangular | Center-crop or resize to fixed square |
| Width / height leakage | High | Real ~1920 px; AI at 512/768/1024 px | Same fix as resolution — remove spatial dimension variation |
| File format leakage | Medium | 80% JPG / 20% PNG; class distribution not yet verified | Cross-tabulate extension vs. class; apply JPEG compression augmentation |
| Brightness leakage (per category) | Medium | Category-specific brightness differences between classes | Brightness augmentation; per-image normalization |
| Compression artifact leakage | Medium | Different compression levels between real and AI JPGs | JPEG compression augmentation during training |
| Generator signature leakage | Medium | AI images from known pipelines at standard resolutions | Augmentation diversity; frequency-domain regularization if needed |

---

## 9. Preprocessing and Feature Engineering

### 9.1 Mandatory Preprocessing

- **Resize all images to a fixed square dimension.** 224x224 is appropriate for standard pretrained CNN backbones. 512x512 is suitable if higher spatial resolution is needed. Do not use letterboxing or zero-padding, as these preserve aspect ratio information in the input.
- **Normalize pixel values before training.** For pretrained backbones, use ImageNet statistics: mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]. For training from scratch, compute channel-wise mean and standard deviation from the training split. Do not train on raw integer pixel values.
- **Run a cross-tabulation of file extension vs. class label** and document the result before any model training begins.

### 9.2 Train/Validation/Test Split

A standard class-stratified random split is insufficient. The split must be stratified across both class and semantic category simultaneously. Each split must contain equal proportions of people, animals, buildings, landscapes, and objects within each class. Failing to stratify by category can produce train and test sets with different brightness or resolution distributions, which would distort validation metrics.

Recommended split: **70% train, 15% validation, 15% test**, all stratified by class x category.

### 9.3 Augmentation Strategy

Augmentation should specifically target the leakage signals identified in this EDA.

| Augmentation | Purpose |
|---|---|
| Random horizontal and vertical flip | General regularization |
| Random rotation up to 90 degrees | Reduces aspect ratio signal |
| Random crop and resize to target size | Removes fixed-dimension information |
| Random JPEG compression (quality 50–95) | Prevents model from learning compression artifacts |
| Color jitter (brightness, contrast, saturation, hue) | Reduces category-specific brightness bias |
| Random grayscale conversion (low probability) | Prevents reliance on color-specific generation artifacts |
| Gaussian noise or blur | Reduces texture sharpness bias between classes |

### 9.4 Recommended Baseline Experiments

These experiments should be run before main model training to quantify the structural leakage in the dataset.

- **Metadata-only classifier:** train a logistic regression or shallow MLP using only width, height, megapixels, and aspect ratio as features. If accuracy is well above 50%, the dataset contains non-visual signals that must be controlled before model performance results can be trusted.
- **File format baseline:** check if file extension alone predicts class using a chi-square test or simple frequency count.
- **Brightness baseline:** train a classifier using per-image mean brightness and standard deviation. Evaluate per category. If performance is above chance for specific categories such as buildings or objects, brightness carries discriminative information in those contexts.
- **Resolution-controlled evaluation:** evaluate the trained model twice — once on the original dataset and once on resolution-normalized inputs. A meaningful accuracy drop in the latter confirms resolution leakage in the original reported performance.

### 9.5 Feature Engineering Directions

Based on the EDA findings, the following features may contribute discriminative power beyond raw pixel values.

- **Frequency-domain features:** AI-generated images often carry artifacts in the Fourier frequency spectrum due to upsampling or convolution operations in the generation process. DFT-based features or frequency-domain analysis may expose generator signatures not visible in pixel space.
- **Local texture features:** given that real images have higher pixel standard deviation (higher contrast), local texture measures such as Local Binary Patterns (LBP) or Gabor filter responses may capture the contrast and sharpness difference between classes.
- **Compression sensitivity:** JPEG blocking artifact measurements may be informative, particularly if format distribution is class-skewed.
- **Semantic category as auxiliary label:** a multi-task model trained to predict both class and category simultaneously may disentangle category-specific brightness and resolution biases from the classification signal, improving generalization.

---

## 10. Summary of Findings

| Finding | Severity / Impact | Required Action |
|---|---|---|
| Dataset balanced by class and category | Positive | None |
| All images are RGB | Positive | None |
| Real images ~5 MP; AI ~0.5 MP | High leakage risk | Mandatory fixed-size resizing |
| Real widths ~1920 px; AI at 512/768/1024 px | High leakage risk | Fixed-size preprocessing |
| AI images square; real images rectangular | High leakage risk | Square crop at training time |
| 80% JPG / 20% PNG; class distribution not verified | Medium leakage risk | Cross-tabulate; add JPEG augmentation |
| Real images have higher pixel std dev (contrast) | Informative feature | Consider texture features in model design |
| Pixel values clipped at 0 and 255 | Training instability risk | Normalize before training |
| Some AI images have raised black floor | Subtle artifact | Potential discriminative feature |
| Category-specific brightness biases (buildings, landscapes, objects) | Medium leakage risk | Brightness augmentation; category-stratified splits |
| Buildings category most anomalous across all metrics | Evaluation risk | Monitor per-category metrics throughout training |
| Real class has suspiciously uniform width — likely preprocessed | Dataset limitation | Document and account for in generalization claims |

In summary, the dataset is well-designed from a sampling perspective. Class and category balance are exemplary, and semantic diversity is sufficient. However, several structural signals correlate with the class label independent of visual content. The most significant of these is image resolution and geometry. If these are not controlled through preprocessing, a model trained on this dataset may report high accuracy while failing to generalize to real-world scenarios where image resolution does not indicate authenticity. All preprocessing and augmentation steps described in Section 9 must be in place before any model performance result can be considered meaningful.

---

*EDA Report | Real vs. AI-Generated Image Classification Dataset | Version 1.0*
