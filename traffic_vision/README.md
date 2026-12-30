# Indian traffic annotation QA

**Where does a standard pretrained detector fail on Bengaluru traffic, and can simple checks send a human to the wrong labels first?**

This project uses [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26), the traffic-camera dataset released by the Indian Institute of Science ([paper](https://arxiv.org/abs/2511.02563)). It takes a random sample of 200 validation images with 2,190 labelled vehicles.

![YOLO11s boxes beside the UVH-26 labels](figures/yolo_vs_uvh26_examples.png)

*The two sampled images with the most three-wheelers, outside the audit set. They are crowded scenes, not typical ones.*

## Main results

1. **Auto-rickshaws are missed or misnamed.** COCO, the dataset YOLO11s was trained on, has no such class. Of 356 labelled three-wheelers, 47% were missed (95% interval 41-53%), 29% were called a car and 18% a truck.
2. **Part of the two-wheeler problem is a labelling rule.** UVH-26 boxes include the rider and COCO boxes don't. Raw YOLO boxes missed 67% of 1,057 two-wheelers. Joining each rider's box to the motorcycle lowered that to 54%, with no retraining.
3. **Ranking labels by suspicion saves review time.** Reviewing the top 20% of boxes found 71% of the mistakes I had added, against 19% in random order.
4. **A size rule needs a human.** The box checker found no structural errors in all 63,497 validation labels. It did flag 3,735 (5.9%) for covering under 0.1% of the image. That flag alone doesn't make a label wrong, because distant vehicles are small.
5. **Indian training data fixes most of it.** IISc's own YOLO11s, trained on UVH-26, missed 15% of three-wheelers and named 83% of all of them correctly.

Every number comes from [`results/metrics_verified.json`](results/metrics_verified.json), and a test checks this page against it.

## 1. Detector failures

![What YOLO11s called each UVH-26 class](figures/detector_outcomes.png)

A labelled vehicle counts as found if a YOLO box with a confidence of at least 0.25 overlaps it with an IoU of at least 0.60, whatever name YOLO gave it. The UVH-26 paper used the same IoU to match boxes from different annotators. With IoU 0.50, 45% of three-wheelers are still missed.

Average precision (AP, IoU 0.50-0.95) for the classes that both datasets share:

| Class | Other vehicles count as errors | Other vehicles ignored |
| :--- | :--- | :--- |
| Car | 0.662 | 0.693 |
| Bus | 0.473 | 0.527 |
| Truck | 0.191 | 0.408 |
| Mean | 0.442 | 0.543 |

Hatchback, sedan, SUV, MUV and van are merged into car, and mini-bus into bus, as in the paper. "Other vehicles" are types that COCO can't name, such as auto-rickshaws and light commercial vehicles. Many of them are called trucks, which is why truck AP changes the most.

### With a model trained on Indian traffic

IISc has published [detectors trained on UVH-26](https://huggingface.co/iisc-aim/UVH-26). This project did not train them. The same 200 images and matching rules, with each model at its own image size:

| Vehicle | Labels | Missed by the COCO model (1280 px) | Missed by IISc's model (640 px) |
| :--- | :--- | :--- | :--- |
| Three-wheeler | 356 | 47% (41-53%) | 15% (11-19%) |
| Two-wheeler | 1,057 | 67% (64-71%) | 20% (17-22%) |
| Truck | 101 | 33% (23-42%) | 25% (17-33%) |
| Bus | 58 | 22% (12-33%) | 33% (20-46%) |

- Buses did not improve, but there are only 58 and the intervals overlap.
- IISc's model did worse at 1280 pixels than at 640, the size it was trained at (mean AP for car, bus and truck 0.392 against 0.557).
- The test images come from the same camera network as IISc's training images, and may have guided their choice of training epoch. Expect weaker results on other cameras.

This model runs the app's **Live Traffic** page. In a browser it gave the same boxes as the Python version for 326 of 326 detections on 30 images (overlap at least 0.80); 325 had the same class, and the browser added 12 more boxes.

## 2. Finding wrong labels

![Share of mistakes found against share of boxes reviewed](figures/label_check_curves.png)

The idea comes from [ObjectLab](https://arxiv.org/abs/2309.00832): compare each label with a detector that never saw it. ObjectLab scores whole images. This is a simplified version that scores single boxes, with detector confidence *c*:

| Mistake | Score |
| :--- | :--- |
| Missing label | *c* × (1 − highest IoU with any label) |
| Misplaced box | *c* × (1 − IoU) with the best same-class detection |
| Wrong class | highest *c* × IoU in another class × (1 − highest *c* × IoU in the same class) |

To test it, I damaged 15% of the car, bus and truck labels in a copy (93 of 612): one third removed, one third shifted, one third renamed. The table shows the mean of 20 random runs.

| Boxes reviewed | Mistakes found, ranked | Mistakes found, random order |
| :--- | :--- | :--- |
| 5% | 31% | 5% |
| 10% | 48% | 9% |
| 20% | 71% | 19% |
| 30% | 81% | 30% |

**These mistakes are artificial**, so real ones may be harder to find. The method also can't check auto-rickshaws, because the detector has no such class. Repeating the test with a detector trained on UVH-26 would be the next step.

## 3. Human audit

**Status: pending.** 15 images with 148 raw YOLO boxes are ready to be corrected by hand in Label Studio. The comparison with the raw boxes will be added when that is finished.

- [Annotation guidelines](ANNOTATION_GUIDELINES.md): classes and six rules
- [Audit steps](AUDIT_STEPS.md)

## Limits

- 200 images from fixed cameras in one city. Rare classes have too few labels for firm conclusions, such as mini-bus with 3.
- The UVH-26 labels are the reference, but they can contain mistakes too.
- This project did not train or fine-tune any detector.
- The scores can't be compared with those in the paper, which uses a different test set.

## Run it

From the repository root, with Python 3.12. No GPU is needed.

```bash
pip install -r traffic_vision/requirements.txt pytest
python -m traffic_vision.sample_uvh26        # downloads about 600 MB from Hugging Face
python -m traffic_vision.preannotate_yolo
python -m traffic_vision.evaluate_detector
python -m traffic_vision.compare_trained_model
python -m traffic_vision.label_checks
python -m traffic_vision.label_studio_io --output audit_package
pytest tests/test_traffic_vision.py
```

The sample's labels and both models' raw boxes are saved in `data/`, so the results can be checked without running the model.

## Licence and credit

- **Code in `traffic_vision/`:** [AGPL-3.0](LICENSE), because it uses Ultralytics YOLO, which has that licence.
- **Images and labels:** UVH-26 by IISc, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: a 200-image sample, drawn boxes and crops.

```
The Urban Vision Hackathon Dataset and Models: Towards Image Annotations and
Accurate Vision Models for Indian Traffic. arXiv:2511.02563
```
