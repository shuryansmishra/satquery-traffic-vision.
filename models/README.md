# uvh26-yolo11s.onnx

YOLO11s trained on UVH-26 by [AIM@IISc](https://huggingface.co/iisc-aim/UVH-26) and converted here to ONNX (dynamic size, opset 17). This project did not train it.

- Source: `weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt`, revision `4a22412775adb6f97f22735647afee976b4638a0`
- Licence: IISc releases the weights under Apache-2.0 and notes that Ultralytics YOLO models are AGPL-3.0. This project follows AGPL-3.0 for this file and `src/traffic/`.
- To rebuild: `YOLO("UVH-26-MV-YOLOv11-S.pt").export(format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17)`
