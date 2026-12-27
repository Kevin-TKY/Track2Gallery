# How Track2Gallery groups people

Track2Gallery assigns a gallery ID to each inferred person in one video. A tracklet is a short sequence of nearby detections. One gallery can contain several tracklets, even when the person leaves the frame and returns.

## Filter crops before tracking

[Dual NMS](../src/track2gallery/filtering/dual_nms.py) runs two independent rounds of non-maximum suppression on the same decoded YOLOv5 predictions. Each uncached frame needs one detector pass.

| Branch | Keep confidence above | Suppress at IoU above | Purpose |
| --- | --- | --- | --- |
| Primary | 0.75 | 0.45 | Select candidate crops |
| Auxiliary | 0.25 | 0.90 | Find possible occlusions, including people missed by the primary branch |

By default, primary boxes must be at least 15% of the frame height and clear the outer 5% margin on every side. Only the auxiliary branch compares boxes for occlusion. It measures the fraction of **each** box covered by the intersection.

1. Process boxes in descending confidence order. Join a duplicate group if mean coverage exceeds 0.85 against every member. Average the coordinates using confidence as the weight.
2. Flag both groups if their mean coverage exceeds 0.25, or if one coverage exceeds 0.40 while the other falls below 0.20.
3. Reject a primary box if a flagged group contains its original prediction index for that frame or has IoU of at least 0.80 with it.

The remaining primary boxes keep their original positions. Two people who overlap almost completely can be mistaken for duplicate detections.

## Link motion, then appearance

The [centroid tracker](../src/track2gallery/tracking/centroid.py) greedily extends each tracklet with the nearest available detection. By default, centers must be less than 60 pixels apart and frame indices must differ by 1–3. Single detections are discarded.

The [association step](../src/track2gallery/association/greedy.py) processes tracklets in start-frame order. An identity is eligible only if its latest tracklet ended **before** the new one began. The system compares the last crop of each eligible identity with the first crop of the new tracklet using cosine similarity. The highest score must **exceed 0.5** by default. A tie with the threshold starts a new identity.

For example, a tracklet starting at frame 80 can reconnect to an identity last seen at frame 20. An identity visible through frame 80 is ineligible, regardless of appearance. There is no maximum gap for reconnection. Similar outfits can lead to false matches, and appearance changes can split one person across galleries.

## Trace a crop back to the video

When tracklets survive, the [pipeline](../src/track2gallery/pipeline.py) decodes the video again to stage JPEGs and encode only tracklet endpoints in batches. This limits frame memory at the cost of an extra decode. Detection records and features still grow with the video.

The [exporter](../src/track2gallery/export.py) places each image under its assigned ID, for example `gallery/0001/frame_00000080.jpg`. Look up the image in `gallery/metadata/detections.csv` for the timestamp, box coordinates and tracklet ID. Follow that ID through `tracklets.json` and `identities.json` in the same metadata directory. Gallery IDs are local to the run.
