# One-shot object finder: find every instance from ONE example box (Guardex AI, Task 2)

**Scenario:** a new product shows up on the line tomorrow. There is no labelled data and no time to train a detector, but every instance of it still has to be found on camera.

**Idea:** the operator draws **one box around one example** of each product (2 seconds of work). The system learns what that product looks like and finds every other instance with classical computer vision only. No YOLO, no SAM, no pre-trained weights.

![pipeline](output/fruits1_result_steps.jpg)

## How it works: search → describe → match

1. **Learn from the example.** Inside the example box, GrabCut (a classical graph-cut segmentation) separates the object from the background. Only the centre of the box is trusted, so a neighbour touching the example does not leak into the model. From the object pixels the system keeps:
   - a colour fingerprint: a Hue–Saturation histogram, lightly smoothed so that nearby shades of the same product still match
   - its size
   - how vivid (saturated) it is
2. **Search: colour back-projection, no sliding window.** Every pixel gets a score: how much its colour belongs to the example rather than to the rest of the scene (the Swain & Ballard ratio histogram). Colours that are everywhere, like the white cloth, score low. This gives an "object-ness" map of the whole image in one pass.
3. **Regions.** Threshold the map, clean it with morphology, and fill holes. **Touching objects are split** with a distance transform: each round object has its own peak at its centre, and each pixel is given to the nearest peak, which cuts along the "waist" between them.
4. **Describe each region** with the same fingerprint as the examples: colour (per-pixel class probability), size, circularity, solidity and saturation.
5. **Match.**
   - **Which product?** Every pixel in the region votes with P(product | colour), Bayes-style, with the scene as an extra "background" class. A colour shared by two products (a yellow apple vs an orange) splits its vote, while a colour only one product has (the dark red of an apple) votes strongly. The label with the most votes wins.
   - **Is it really one?** The region must be the right size, round and solid enough, and as vivid as the product. Otherwise it is rejected. This is what removed the orange zig-zag border of the cloth, the wall and the wooden table.

Speed at 800×600 on a laptop CPU: about **0.15–0.2 s** to search and match the image. Learning a new product (GrabCut) takes about 1 s, once per product.

## Results

**Test photo:** 4 apples + 4 oranges on a plain cloth, CCTV-like angle. It includes two apples touching, an apple touching an orange, apples that are half yellow, and orange-coloured distractors (the cloth border).

To avoid judging on a "lucky" example, `evaluate.py` runs **every possible example choice** (each apple × each orange = 16 runs) against hand-marked ground truth:

| Setting | Result |
|---|---|
| One example per product (all 16 choices) | **117 / 128 objects correct (91%)**, 8/16 images perfect, 7 false detections in total |
| A clean, typical example (isolated apple + isolated orange) | 8/8 correct |
| Two examples for apples (one red + one yellow), any orange | **8/8 correct, 4/4 runs** |

**Where it fails, and why.** The weakest case is when the only apple example is the **dark red** apple. The other apples are mostly **yellow**, and yellow is closer to orange than to dark red, so some apples get called oranges. From colour alone a person would make the same mistake. One example cannot show the whole colour range of a product.

The fix is built in: give **2 examples** when a product comes in different shades (a red and a yellow apple). Each example is kept as its own model, not averaged.

A few false detections come from a wooden stool at the top edge of the photo, which has an apple-like brown colour and a roundish shape.

**What I would add next:**
- a texture descriptor (e.g. LBP: an orange's dimpled peel vs an apple's smooth skin), so that colour is not the only signal
- running on a region of interest (the belt or table only)
- an operator feedback loop, where a wrongly found item becomes a negative example

## Run it

```bash
pip install -r requirements.txt

# draw the example boxes with the mouse (a window opens per product)
python fruit_finder.py --image images/fruits1.jpg --labels apple orange --select --steps

# or pass boxes (x,y,w,h in original image pixels); repeat --example for few-shot
python fruit_finder.py --image images/fruits1.jpg \
    --example apple:878,135,97,115 --example orange:160,584,172,144 --steps

# test all 16 one-example choices against ground truth
python evaluate.py
```

Outputs go to `output/`:
- `*_result.jpg`: boxes and labels
- `*_result_steps.jpg`: the 4-step picture above
- `*_result.json`: every region found or rejected, with its scores and the reason

## Files

- `fruit_finder.py`: the whole method
- `evaluate.py`: ground truth plus the 16-run robustness test
- `images/`: input photo(s)
- `output/`: result images
