// YOLO (Ultralytics YOLO26 / YOLO11 detect) inference in TensorFlow.js.
// Model: Ultralytics `format="saved_model"` export converted with
//   tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model \
//       yolo26n_saved_model yolo26n_web_model
// Graph model I/O (verified): input "images" float32 [1, 640, 640, 3] (NHWC, RGB, 0..1),
// output [1, 84, 8400] = (cx, cy, w, h, 80 class scores) in 640x640 letterboxed pixels; needs NMS.
// Usage (after <script src=".../tf.min.js">):
//   const model = await tf.loadGraphModel("yolo26n_web_model/model.json");
//   const dets = await detectYOLO(model, imgOrVideoOrCanvas, { conf: 0.25, iou: 0.5 });
//   // -> [{ x1, y1, x2, y2, score, classId, label }] in source-image pixels

const COCO_NAMES = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
  "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep",
  "cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
  "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
  "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
  "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
  "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
  "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"];

async function detectYOLO(model, source, { conf = 0.25, iou = 0.5, maxDet = 300, size = 640,
                                           names = COCO_NAMES, classes = null } = {}) {
  // 1. letterbox: keep aspect ratio, pad to size x size with gray 114 (as Ultralytics does)
  const [input, meta] = tf.tidy(() => {
    const img = tf.browser.fromPixels(source);                // int32 [h, w, 3] RGB
    const [h0, w0] = img.shape;
    const r = Math.min(size / h0, size / w0);
    const nh = Math.round(h0 * r), nw = Math.round(w0 * r);
    const top = Math.floor((size - nh) / 2), left = Math.floor((size - nw) / 2);
    const resized = tf.image.resizeBilinear(img, [nh, nw], false, true);   // halfPixelCenters like cv2
    const padded = resized.pad([[top, size - nh - top], [left, size - nw - left], [0, 0]], 114);
    return [padded.div(255).expandDims(0), { r, top, left, w0, h0 }];
  });

  // 2. run the graph model; [1, 84, 8400] -> [8400, 84]
  const out = model.predict(input);
  input.dispose();
  const [boxesYX, scores, classIds] = tf.tidy(() => {
    const p = out.squeeze([0]).transpose();                   // [8400, 4 + nc]
    const xywh = p.slice([0, 0], [-1, 4]);
    const cls = p.slice([0, 4], [-1, -1]);
    const score = cls.max(1), id = cls.argMax(1);
    const [cx, cy, w, h] = tf.split(xywh, 4, 1);
    // per-class NMS trick: shift boxes by classId * size so classes never overlap
    const off = id.toFloat().expandDims(1).mul(size * 2);
    const y1 = cy.sub(h.div(2)).add(off), x1 = cx.sub(w.div(2)).add(off);
    const y2 = cy.add(h.div(2)).add(off), x2 = cx.add(w.div(2)).add(off);
    return [tf.concat([y1, x1, y2, x2], 1), score, id];       // NMS wants [y1, x1, y2, x2]
  });
  out.dispose();

  // 3. NMS (async: avoids blocking the UI thread on the GPU->CPU read)
  const keep = await tf.image.nonMaxSuppressionAsync(boxesYX, scores, maxDet, iou, conf);
  const picked = [tf.gather(boxesYX, keep), tf.gather(scores, keep), tf.gather(classIds, keep)];
  const [kb, ks, kc] = await Promise.all([picked[0].array(), picked[1].data(), picked[2].data()]);
  tf.dispose([boxesYX, scores, classIds, keep, ...picked]);

  // 4. undo class offset + letterbox -> source pixels
  const { r, top, left, w0, h0 } = meta;
  const clamp = (v, hi) => Math.min(Math.max(v, 0), hi);
  const dets = [];
  for (let i = 0; i < kb.length; i++) {
    const c = kc[i], off = c * size * 2;
    if (classes && !classes.includes(c)) continue;
    const [y1, x1, y2, x2] = kb[i].map(v => v - off);
    dets.push({ x1: clamp((x1 - left) / r, w0), y1: clamp((y1 - top) / r, h0),
                x2: clamp((x2 - left) / r, w0), y2: clamp((y2 - top) / r, h0),
                score: ks[i], classId: c, label: names[c] ?? String(c) });
  }
  return dets;
}

if (typeof module !== "undefined") module.exports = { detectYOLO, COCO_NAMES };
