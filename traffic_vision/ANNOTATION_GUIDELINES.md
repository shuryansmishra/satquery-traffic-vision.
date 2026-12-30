# Annotation guidelines for Indian traffic

These rules are for vehicles in fixed traffic-camera images. They follow the class definitions in the
[UVH-26 paper](https://arxiv.org/abs/2511.02563), with some classes merged to make a 15-image audit practical.

![One example for each rule that needs a picture](figures/guideline_examples.png)

*Dashed red marks the example. Boxes and classes are from UVH-26 (CC BY 4.0); none of these images are in the audit set.*

## Classes

| Key | Class | Includes |
| :--- | :--- | :--- |
| 1 | Auto-rickshaw | Every three-wheeler, for passengers or goods |
| 2 | Two-wheeler | Motorcycles and scooters, with everyone on them |
| 3 | Car | Hatchback, sedan, SUV, MUV and van |
| 4 | Bus | Full-size bus and mini-bus |
| 5 | Truck | Medium and heavy goods vehicles |
| 6 | Light commercial vehicle | Small four-wheeled goods carriers |
| 7 | Tempo-traveller | Large passenger vans of this type |
| 8 | Bicycle | Bicycle with its rider |
| 9 | Other vehicle | Vehicles that fit no other class, such as a tractor |

## Six rules

1. **One box for a two-wheeler and everyone on it.** Include the rider and any pillion. Don't draw separate boxes for people. COCO models box only the motorcycle, so most raw boxes need stretching upwards.
2. **Three wheels means Auto-rickshaw.** This includes cargo versions, which are easy to mistake for a small truck. COCO has no such class, so a raw box on one is always misnamed.
3. **Separate small goods carriers from trucks.** Use Light commercial vehicle for a small four-wheeled carrier and Truck for a larger one. If you can't decide, compare it with the cars nearby.
4. **Separate a Tempo-traveller from a bus.** Use Tempo-traveller for the large van shape. A mini-bus with a bus body is a Bus.
5. **Box only what you can see.** When a vehicle is partly hidden or cut off by the image edge, don't guess the hidden part. Draw overlapping vehicles as separate boxes.
6. **Label a distant vehicle only if you can name its class.** If you can't, leave it out. Don't draw one box around a group. Parked vehicles count.

## Out of scope

Pedestrians, animals, signs, potholes and barricades matter for a full Indian road dataset, but UVH-26 has no labels for them. There would be nothing to check the audit against, so they are left out here.
