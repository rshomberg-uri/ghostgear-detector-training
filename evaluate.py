'''
Step 3 of 3: score a trained model against images it has never seen.

WHY A SEPARATE "TEST" SPLIT
The dataset is divided into three independent groups of survey transects: train
(what the model actually learns from), val (checked periodically during training
to decide when to stop - see --patience in train.py), and test (never touched
until now). Scoring against train would be like grading a survey crew on sites
they already knew the answer to - it flatters the number without proving the
model generalizes to sonar it's never seen. Only test-set numbers mean anything
for "will this actually work on a new survey."

THE FIVE NUMBERS THIS PRINTS
  Precision@50  Of every box the model predicted, what fraction was a real pot?
                Low precision = calling clutter a pot (false alarms) - the same
                failure mode you already watch for reading shadows by eye.
  Recall@50     Of every real pot in the images, what fraction did the model
                find? Low recall = missed targets.
  F1@50         One number balancing the two above, so a model can't win just by
                flagging everything (inflates recall) or almost nothing (inflates
                precision).
  mAP@50        Instead of one confidence cutoff, this sweeps the model's
                sensitivity dial across its whole range and scores it across that
                entire sweep - like scoring a detector across many gain settings
                instead of judging it at one.
  mAP@50-95     The same idea, but also demanding progressively tighter box
                overlap (not just "found it," but "found it precisely"). Harder
                to score well on than mAP@50.
"@50" in each name refers to the overlap threshold (IoU, Intersection over
Union) used to decide a predicted box "hit" the true one: at least 50% overlap.

This computes all five with the same library the paper's own Table 3 used
(`supervision`, pinned to the paper's v0.27.0 in environment.yml, IoU 0.5):

    Model    Precision@50  Recall@50  F1@50   mAP@50  mAP@50-95
    YOLOv12  0.516         0.263      0.348   0.157   0.060
    YOLOv26  0.667         0.085      0.150   0.074   0.030
    RF-DETR  0.006         0.979      0.011   0.379   0.148

TWO WAYS TO SCORE: "standard" AND "paper-style"
By default this prints the standard way to score a detector: mAP from every
prediction (confidence cutoff 0.001), and Precision/Recall/F1 at one sensible
operating point (cutoff 0.25, Ultralytics' default).

The paper doesn't say what confidence cutoff it used. We worked it out by
scoring the paper's own released YOLOv26 model (see "Scoring the paper's own
models" below): it reproduces the paper's whole YOLOv26 row (0.667, 0.085,
0.150, 0.074, 0.030) when ONE cutoff of 0.25 is applied before everything is
scored, mAP included. In other words, the paper ran the model at Ultralytics'
default confidence (0.25) and computed all five numbers from those boxes.

Add --paper-scoring to print a second row scored that way, so you can compare
your model to the paper like-for-like. Precision/Recall/F1 come out the same as
the standard row (both use 0.25); mAP comes out much lower. That's the point to
notice: cutting predictions at 0.25 before computing mAP throws away most of the
sweep mAP is supposed to measure, and it punishes models that score their
correct boxes cautiously (YOLOv26 does). Same model, very different numbers,
purely from how it was scored.

SCORING THE PAPER'S OWN MODELS
The paper's trained models are in its Zenodo archive (linked from the dataset
page): gv-yolo12/weights.onnx and gv-yolo26/weights.onnx. They load directly:
    python evaluate.py --weights <archive>/gv-yolo26/weights.onnx \\
        --data <dataset>/data.yaml --split test --paper-scoring
That puts your model and theirs side by side under identical scoring. Their
YOLOv26 matches the paper's table exactly; their YOLOv12 comes close but not
exactly (its recall here is a bit higher than the paper reports; the paper's
YOLOv12 was trained on a different version of the Roboflow dataset than its
YOLOv26, which may explain it).

HOW MUCH DOES THE 50% OVERLAP RULE COST? (--match-rules)
"@50" means a predicted box only counts if it overlaps the labelled box by at
least half (IoU 0.5). Look at the example figures from visualize.py and you'll
see pots the model clearly found, scored as BOTH a miss and a false alarm,
because its box is smaller (or bigger) than the label drawn around the pot. In
this dataset the label boxes are drawn inconsistently: some are snug around the
bright return, some have a lot of seafloor padding, some include the shadow.
For an object only 20-60 pixels across, a box that is a few pixels off fails
the 50% rule.

--match-rules prints Precision/Recall/F1 (at --pr-conf) under looser rules too:
    IoU >= 0.5        the standard rule (should match the standard row above)
    IoU >= 0.3, 0.1   partial overlap is enough
    any overlap       the boxes touch at all
    centre in label   the centre of the predicted box falls inside the label box
                      (a good "did it find the pot?" rule that a huge sloppy
                      box can't game as easily as "any overlap")
    centre <= R px    with --center-radius R: predicted centre within R pixels of
                      the label centre (the images have no fixed metres-per-pixel,
                      so this is in pixels, not metres)
Each pot can be claimed by one prediction only; the most confident prediction
picks first. Unlike supervision's Precision (the standard and paper-style rows),
this table counts boxes predicted on images with no labelled pots as false
alarms, so its IoU >= 0.5 precision can be lower than the row above. It matches
visualize.py. If F1 jumps between IoU 0.5 and the looser rules, most of your
"errors" are box-size disagreements, not missed pots. That's a finding about
the labels, not the model.

USAGE
    python evaluate.py --weights runs/yolo12s/train/weights/best.pt \\
        --data <dataset>/data.yaml --split test

    # add the paper-style row (one cutoff for everything; 0.25 unless --paper-conf)
    python evaluate.py --weights runs/yolo26s/train/weights/best.pt \\
        --data <dataset>/data.yaml --split test --paper-scoring

    # how much of the "error" is box size? (add --center-radius 20 for a pixel-radius row)
    python evaluate.py --weights runs/yolo26s/train/weights/best.pt \\
        --data <dataset>/data.yaml --split test --match-rules
'''

import argparse
import os

import numpy as np
import supervision as sv
import yaml


def match_score(predictions, targets, kind, value):
    '''Precision, recall, F1 and hit count under one matching rule (see --match-rules).

    kind 'iou': overlap >= value (value 0 means any overlap at all).
    kind 'inside': predicted box centre inside the label box.
    kind 'radius': predicted centre within `value` pixels of the label centre.
    One-to-one: the most confident prediction claims first; among the labels it
    could claim, it takes the one it overlaps most (or is closest to, for radius).
    Prediction and label must have the same class.
    '''
    tp = n_pred = n_true = 0
    for pred, true in zip(predictions, targets):
        n_pred += len(pred)
        n_true += len(true)
        if len(pred) == 0 or len(true) == 0:
            continue
        overlap = sv.box_iou_batch(pred.xyxy, true.xyxy)
        pc = (pred.xyxy[:, :2] + pred.xyxy[:, 2:]) / 2
        tc = (true.xyxy[:, :2] + true.xyxy[:, 2:]) / 2
        dist = np.linalg.norm(pc[:, None, :] - tc[None, :, :], axis=2)
        if kind == 'iou':
            ok = overlap > 0 if value == 0 else overlap >= value
            pref = overlap
        elif kind == 'inside':
            ok = ((pc[:, None, 0] >= true.xyxy[None, :, 0]) & (pc[:, None, 0] <= true.xyxy[None, :, 2]) &
                  (pc[:, None, 1] >= true.xyxy[None, :, 1]) & (pc[:, None, 1] <= true.xyxy[None, :, 3]))
            pref = overlap
        else:
            ok = dist <= value
            pref = -dist
        ok &= pred.class_id[:, None] == true.class_id[None, :]
        claimed = np.zeros(len(true), dtype=bool)
        for j in np.argsort(-pred.confidence):
            cand = np.where(ok[j] & ~claimed)[0]
            if len(cand):
                claimed[cand[np.argmax(pref[j, cand])]] = True
                tp += 1
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1, tp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', required=True, help='Path to a trained best.pt (written by train.py)')
    ap.add_argument('--data', required=True, help='Path to data.yaml')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'],
                     help='Which portion of the dataset to score against. Always use "test" for a real '
                          'result - see the note above on why train/val numbers are misleading.')

    # Why two different confidence thresholds, not one:
    ap.add_argument('--map-conf', type=float, default=0.001,
                     help='Confidence threshold used ONLY for computing mAP. mAP needs to see every '
                          'prediction, including low-confidence ones, to sweep across the full range - so '
                          'this is deliberately left very low ("almost no filtering"). Do not reuse this '
                          'value for Precision/Recall; see --pr-conf.')
    ap.add_argument('--pr-conf', type=float, default=0.25,
                     help='Confidence threshold for the Precision@50/Recall@50/F1@50 numbers specifically '
                          '- Ultralytics\' own standard default. Unlike mAP, Precision/Recall are measured '
                          'at ONE fixed operating point, not swept. Reusing --map-conf\'s near-zero '
                          'threshold here would flood the count with barely-above-noise "predictions" and '
                          'collapse precision artificially - which is exactly what happened on the first '
                          'run of this script (Precision@50 came out ~0.04 on a model that clearly wasn\'t '
                          'that bad), before the two were split apart.')
    ap.add_argument('--iou', type=float, default=0.5,
                     help='How much a predicted box must overlap the true box to count as a correct '
                          'detection (0-1). Paper: 0.5, i.e. at least half overlap. Note: supervision\'s '
                          'Precision/Recall always report the 0.5 value, so this is a reminder of what '
                          '"@50" means rather than a knob.')
    ap.add_argument('--paper-scoring', action='store_true',
                     help='Also print a "paper-style" row: ONE confidence cutoff (--paper-conf) applied '
                          'to every prediction before ALL five numbers are computed, mAP included. This '
                          'is how the paper scored its Table 3: it reproduces the paper\'s YOLOv26 row '
                          'exactly when run on the paper\'s own released model (see the top of this file).')
    ap.add_argument('--paper-conf', type=float, default=0.25,
                     help='The single cutoff --paper-scoring uses. 0.25 = Ultralytics\' default '
                          'confidence, the value that reproduces the paper\'s table.')
    ap.add_argument('--nms-iou', type=float, default=None,
                     help='When the model draws several overlapping boxes on one object, it keeps the '
                          'most confident and drops any other box overlapping it by more than this '
                          '(non-maximum suppression). Left unset, Ultralytics uses its own default for '
                          'the model, which is what training and every earlier result used. The paper '
                          'doesn\'t say what it used, so if you set this, report it.')
    ap.add_argument('--match-rules', action='store_true',
                     help='Also print Precision/Recall/F1 (at --pr-conf) under looser matching rules: '
                          'IoU 0.5, 0.3, 0.1, any overlap, and predicted centre inside the label box. '
                          'Shows how much of the "error" is box-size disagreement (see the top of this file).')
    ap.add_argument('--center-radius', type=float, default=None,
                     help='With --match-rules, add a row where a prediction counts if its centre is '
                          'within this many PIXELS of the label centre.')
    args = ap.parse_args()

    with open(args.data) as f:
        data_cfg = yaml.safe_load(f)
    base = data_cfg.get('path', os.path.dirname(args.data))
    rel = data_cfg[args.split]  # e.g. "images/test"
    images_dir = os.path.join(base, rel)
    labels_dir = os.path.join(base, rel.replace('images', 'labels'))

    print('Loading {} split: {}'.format(args.split, images_dir))
    dataset = sv.DetectionDataset.from_yolo(
        images_directory_path=images_dir,
        annotations_directory_path=labels_dir,
        data_yaml_path=args.data,
    )
    print('{} images, {} classes: {}'.format(len(dataset), len(dataset.classes), dataset.classes))

    from ultralytics import YOLO
    model = YOLO(args.weights)

    # ONE prediction pass at the lowest cutoff anything below needs, then each
    # scoring style keeps only the boxes at or above its own cutoff. This gives
    # the same boxes as re-running the model at each cutoff (overlap removal
    # never lets a less confident box knock out a more confident one), at a
    # fraction of the run time.
    cutoffs = [args.map_conf, args.pr_conf] + ([args.paper_conf] if args.paper_scoring else [])
    nms = {} if args.nms_iou is None else {'iou': args.nms_iou}
    predictions = []
    targets = []
    for image_path, image, ground_truth in dataset:
        result = model.predict(image, conf=min(cutoffs), verbose=False, **nms)[0]
        predictions.append(sv.Detections.from_ultralytics(result))
        targets.append(ground_truth)

    def above(cutoff):
        return [d[d.confidence >= cutoff] for d in predictions]

    def score(map_conf, pr_conf):
        '''All five numbers: mAP from boxes >= map_conf, P/R/F1 from boxes >= pr_conf.'''
        m = sv.metrics.MeanAveragePrecision().update(above(map_conf), targets).compute()
        p = float(sv.metrics.Precision().update(above(pr_conf), targets).compute().precision_at_50)
        r = float(sv.metrics.Recall().update(above(pr_conf), targets).compute().recall_at_50)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return p, r, f1, float(m.map50), float(m.map50_95)

    rows = [('standard (mAP conf>={:g}, P/R conf>={:g})'.format(args.map_conf, args.pr_conf),
             score(args.map_conf, args.pr_conf))]
    if args.paper_scoring:
        rows.append(('paper-style (everything conf>={:g})'.format(args.paper_conf),
                     score(args.paper_conf, args.paper_conf)))

    print()
    print('Model: {}   (NMS IoU: {})'.format(
        args.weights, 'Ultralytics default' if args.nms_iou is None else '{:g}'.format(args.nms_iou)))
    print('{:<44} {:>12} {:>10} {:>8} {:>8} {:>10}'.format(
        'Scoring', 'Precision@50', 'Recall@50', 'F1@50', 'mAP@50', 'mAP@50-95'))
    for label, (p, r, f1, m50, m5095) in rows:
        print('{:<44} {:>12.3f} {:>10.3f} {:>8.3f} {:>8.3f} {:>10.3f}'.format(label, p, r, f1, m50, m5095))
    # supervision's Precision quietly skips images that have no labelled pots, so any
    # box the model draws on an empty image is never counted as a false alarm.
    empty = [d for d, t in zip(above(args.pr_conf), targets) if len(t) == 0]
    if empty:
        print('Note: {} of {} images have no labelled pots. supervision\'s Precision ignores the {} boxes '
              'predicted on them (conf>={:g}),\nso the Precision@50 above leaves those false alarms out. '
              'The --match-rules table and visualize.py count them.'.format(
                  len(empty), len(targets), sum(len(d) for d in empty), args.pr_conf))
    if args.match_rules:
        rules = [('IoU >= 0.5', 'iou', 0.5), ('IoU >= 0.3', 'iou', 0.3), ('IoU >= 0.1', 'iou', 0.1),
                 ('any overlap', 'iou', 0.0), ('centre in label', 'inside', None)]
        if args.center_radius is not None:
            rules.append(('centre <= {:g} px from label centre'.format(args.center_radius),
                          'radius', args.center_radius))
        print()
        print('Matching rules, Precision/Recall/F1 at conf>={:g}:'.format(args.pr_conf))
        print('{:<44} {:>12} {:>10} {:>8} {:>8}'.format('Rule', 'Precision', 'Recall', 'F1', 'hits'))
        kept = above(args.pr_conf)
        for label, kind, value in rules:
            p, r, f1, tp = match_score(kept, targets, kind, value)
            print('{:<44} {:>12.3f} {:>10.3f} {:>8.3f} {:>8d}'.format(label, p, r, f1, tp))

    print()
    print('Paper Table 3, for reference (compare to the paper-style row):')
    print('YOLOv12  0.516  0.263  0.348  0.157  0.060')
    print('YOLOv26  0.667  0.085  0.150  0.074  0.030')
    print('RF-DETR  0.006  0.979  0.011  0.379  0.148')


if __name__ == '__main__':
    main()
